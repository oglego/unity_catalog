#include "storage/unity_catalog.hpp"
#include "duckdb/catalog/catalog_entry/table_catalog_entry.hpp"
#include "storage/uc_schema_entry.hpp"
#include "storage/uc_table_entry.hpp"
#include "storage/uc_table_set.hpp"
#include "storage/uc_transaction.hpp"
#include <chrono>
#include "duckdb/storage/statistics/base_statistics.hpp"
#include "duckdb/storage/table_storage_info.hpp"
#include "duckdb/main/database.hpp"

#include "uc_api.hpp"
#include "uc_utils.hpp"
#include "uc_logging.hpp"
#include "uc_multi_file_list.hpp"
#include "uc_irc_expression.hpp"

#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp"
#include "duckdb/common/multi_file/multi_file_reader.hpp"
#include "duckdb/common/table_column.hpp"
#include "duckdb/parser/tableref/table_function_ref.hpp"
#include "duckdb/main/secret/secret_manager.hpp"

namespace duckdb {

// Table identity and the fallback context, fixed at GetScanFunction time. The only mutable field is
// filter_json, which the optimizer fills in if it runs; everything derived from the scan plan lives
// in UCScanPlanGlobalState instead, so it is rebuilt per execution rather than baked into a plan
// that may be cached and replayed against expired credentials.
struct UCScanPlanBindData : public FunctionData {
	string catalog_name;
	string schema_name;
	string table_name;
	string storage_location;
	UCCredentials credentials;
	string scan_plan_endpoint;
	// Handles to live catalog state, not to plan state: this struct being const says nothing about
	// what they point at, and optional_ptr (unlike a raw pointer) would propagate the const.
	mutable optional_ptr<UnityCatalog> uc_catalog;
	mutable optional_ptr<TableInformation> table; // for the Delta fallback when /plan fails
	unique_ptr<EntryLookupInfo> lookup_info;

	//! Serialized WHERE predicates. Empty is a valid plan request meaning "no server-side pruning",
	//! which is exactly what happens when the filter-pushdown optimizer doesn't run.
	string filter_json;

	unique_ptr<FunctionData> Copy() const override {
		auto result = make_uniq<UCScanPlanBindData>();
		result->catalog_name = catalog_name;
		result->schema_name = schema_name;
		result->table_name = table_name;
		result->storage_location = storage_location;
		result->credentials = credentials;
		result->scan_plan_endpoint = scan_plan_endpoint;
		result->uc_catalog = uc_catalog; // non-owning handles: copy the view, not the object
		result->table = table;
		if (lookup_info) {
			result->lookup_info = make_uniq<EntryLookupInfo>(*lookup_info);
		}
		result->filter_json = filter_json;
		return std::move(result);
	}
	// Conservative on purpose: reporting "never equal" only ever costs a missed plan reuse, whereas
	// a wrong "equal" would share a plan between two different tables.
	bool Equals(const FunctionData &) const override {
		return false;
	}
};

// One scan plan and the inner scan it feeds: parquet over the planned files, or the Delta scan when
// /plan failed.
struct UCScanPlanGlobalState : public GlobalTableFunctionState {
	unique_ptr<FunctionData> inner_bind_data;
	unique_ptr<GlobalTableFunctionState> inner_global;
	table_function_init_local_t inner_init_local = nullptr;
	table_function_t inner_scan = nullptr;
	table_function_progress_t inner_progress = nullptr;

	idx_t MaxThreads() const override {
		return inner_global ? inner_global->MaxThreads() : 1;
	}
};

// Adopt `fn` (already bound into gstate.inner_bind_data) as the inner scan. Both the scan-plan and
// Delta-fallback paths go through here so neither can forget one of the pointers.
static void AdoptInnerScan(ClientContext &context, UCScanPlanGlobalState &gstate, const TableFunction &fn,
                           TableFunctionInitInput &input) {
	if (fn.get_virtual_columns) {
		fn.get_virtual_columns(context, gstate.inner_bind_data.get());
	}
	gstate.inner_init_local = fn.init_local;
	gstate.inner_scan = fn.function;
	gstate.inner_progress = fn.table_scan_progress;
	TableFunctionInitInput inner_input(gstate.inner_bind_data.get(), input.column_ids, input.projection_ids,
	                                   input.filters);
	gstate.inner_global = fn.init_global(context, inner_input);
}

// The Delta read path: both the non-scan-plan branch and the /plan-failure fallback land here.
static TableFunction BuildDeltaScan(ClientContext &context, TableInformation &table, const EntryLookupInfo &lookup_info,
                                    unique_ptr<FunctionData> &bind_data) {
	table.RefreshCredentials(context);
	table.InternalAttach(context);
	auto &delta_catalog = *table.GetInternalCatalog();
	auto &schema = delta_catalog.GetSchema(context, Identifier::DefaultSchema());
	auto transaction = schema.GetCatalogTransaction(context);
	auto table_entry = schema.LookupEntry(transaction, lookup_info);
	if (!table_entry) {
		table.ThrowNoDeltaTable();
	}
	auto &delta_table = table_entry->Cast<TableCatalogEntry>();
	return delta_table.GetScanFunction(context, bind_data, lookup_info);
}

// A copy of the built-in parquet_scan overload taking `argument_type` (the bind mutates the function, so it
// must be a mutable copy, not the catalog's).
static TableFunction CopyParquetScanFunction(ClientContext &context, const LogicalType &argument_type) {
	auto &sys_cat = Catalog::GetSystemCatalog(context);
	auto &parquet_entry = sys_cat.GetEntry<TableFunctionCatalogEntry>(
	    context, QualifiedName({Identifier(DEFAULT_SCHEMA)}, Identifier("parquet_scan")));
	return *parquet_entry.functions.GetFunctionByArguments(context, {argument_type});
}

// Binds `parquet_fn` over `inputs` the way a bound call would. Nothing is read back off the BoundTableFunction
// afterwards, and the column names/types the bind reports are not needed by the callers.
static unique_ptr<FunctionData> BindParquetScan(ClientContext &context, TableFunction &parquet_fn,
                                                vector<Value> inputs, named_argument_map_t named_params = {}) {
	vector<LogicalType> input_table_types;
	vector<Identifier> input_table_names;
	TableFunctionRef dummy_ref;
	vector<LogicalType> return_types;
	vector<Identifier> return_names;
	BoundTableFunction bound_parquet_fn(parquet_fn);
	TableFunctionBindInput bind_input(inputs, named_params, input_table_types, input_table_names, nullptr, nullptr,
	                                  bound_parquet_fn, dummy_ref);
	return parquet_fn.bind(context, bind_input, return_types, return_names);
}

// ---------------------------------------------------------------------------
// UCScanPlanTableFunction callbacks
// ---------------------------------------------------------------------------

// The optimizer runs this only to capture the predicate; the scan plan itself happens in
// init_global, so a query that never reaches filter pushdown still scans correctly (it just gets
// no server-side pruning).
static void UCScanPlanPushdownFilter(ClientContext &context, LogicalGet &get, FunctionData *bind_data_p,
                                     vector<unique_ptr<Expression>> &filters) {
	auto &bd = bind_data_p->Cast<UCScanPlanBindData>();
	if (filters.empty()) {
		// The optimizer calls this a second time once the predicates have become table filters, with
		// nothing left to serialize. That call carries no information, so it must not overwrite what
		// the first one captured.
		return;
	}
	try {
		bd.filter_json = SerializeFiltersToIRC(filters);
	} catch (const std::exception &e) {
		// Serialization is best-effort: the filter is a pruning hint, so losing it costs speed, not
		// correctness, and must never fail the query.
		bd.filter_json.clear();
		UC_LOG_WARNING(context, "api-irc.PlanTableScan %s.%s.%s filter serialization failed, planning unfiltered: %s",
		               bd.catalog_name, bd.schema_name, bd.table_name, e.what());
	}
	// Filters are deliberately NOT cleared: DuckDB's own Filter operator re-applies them, which is
	// what makes a lossy server-side filter safe (design doc §2.3-2.4).
}

// Plan the scan and bind whatever will actually read it. This runs per execution, so a re-executed
// prepared statement re-plans rather than replaying a stale file list on expired credentials.
static unique_ptr<GlobalTableFunctionState> UCScanPlanInitGlobal(ClientContext &context,
                                                                 TableFunctionInitInput &input) {
	auto &bd = input.bind_data->Cast<UCScanPlanBindData>();
	auto gstate = make_uniq<UCScanPlanGlobalState>();

	// Only the /plan call belongs in this try: it is what the UNAVAILABLE latch describes. Widening
	// it would let one bad table (an S3 403, a corrupt footer) disable scan planning for the whole
	// catalog for 15 minutes.
	UCScanPlanResult plan;
	try {
		plan = UCAPI::PlanTableScan(context, bd.catalog_name, bd.schema_name, bd.table_name, bd.credentials,
		                            bd.scan_plan_endpoint, bd.filter_json);
		if (plan.status != UCScanPlanStatus::COMPLETED) {
			// A terminal non-completed status arrives as a 200 -- a value, not an exception -- so
			// without this the scan would proceed with no files.
			throw IOException("scan-plan: planning for '%s.%s.%s' returned status '%s'%s%s%s%s", bd.catalog_name,
			                  bd.schema_name, bd.table_name, UCScanPlanStatusToString(plan.status),
			                  plan.error_type.empty() ? "" : " type=", plan.error_type,
			                  plan.error_message.empty() ? "" : ": ", plan.error_message);
		}
	} catch (const InterruptException &) {
		throw; // query cancel/timeout is not a scan-plan failure — must not be wrapped or trigger fallback
	} catch (std::exception &e) {
		// Mark this attach's scan-plan endpoint UNAVAILABLE so later scans skip it (re-probed after
		// the wall-clock window; scan-plan-gating.md). For now every failure is treated the same
		// (404/405/5xx/network/non-completed status -- "treat like 404").
		if (bd.uc_catalog) {
			bd.uc_catalog->MarkScanPlanUnavailable();
		}
		UC_LOG_WARNING(context, "api-irc.PlanTableScan %s.%s.%s failed, falling back to Delta: %s", bd.catalog_name,
		               bd.schema_name, bd.table_name, e.what());
		// Fall back to Delta for THIS query. Needs a DELTA-format table and the fallback context
		// captured at bind time; else re-raise.
		if (!bd.table || !bd.lookup_info || bd.table->table_data->data_source_format != "DELTA") {
			throw IOException("UC scan plan API call failed for table '%s' and no Delta fallback is "
			                  "available: %s",
			                  bd.table_name, e.what());
		}
		auto delta_fn = BuildDeltaScan(context, *bd.table, *bd.lookup_info, gstate->inner_bind_data);
		AdoptInnerScan(context, *gstate, delta_fn, input);
		return std::move(gstate);
	}
	if (bd.uc_catalog) {
		bd.uc_catalog->MarkScanPlanAvailable();
	}

	// httpfs authenticates off secrets, so these must exist before parquet binds. One per credential, named by its
	// index and scoped on its own prefix, not a table location: one plan can carry credentials for several prefixes.
	// The name carries the attachment too: two attachments can expose the same catalog.schema.table, and the drops
	// below must not remove the other one's secrets.
	string attachment = bd.uc_catalog ? bd.uc_catalog->GetName().GetIdentifierName() : string();
	string secret_prefix = "__internal_uc_scanplan__" + attachment + "__" + bd.catalog_name + "__" + bd.schema_name +
	                       "__" + bd.table_name + "__";
	idx_t credential_count = plan.storage_credentials.size();
	for (idx_t i = 0; i < credential_count; i++) {
		auto prefix = PlanCredentialScope(plan.storage_credentials[i].first, bd.storage_location);
		auto credentials = CredentialsFromConfig(plan.storage_credentials[i].second, prefix);
		// The region is the one the credential carries (`client.region`), if any.
		ApplyVendedCredentials(context, secret_prefix + to_string(i), prefix, credentials, string());
	}
	// An earlier plan in this transaction may have vended more credentials; drop the secrets beyond this plan's.
	auto &secret_manager = SecretManager::Get(context);
	auto transaction = CatalogTransaction::GetSystemCatalogTransaction(context);
	vector<string> stale;
	for (auto &entry : secret_manager.AllSecrets(transaction)) {
		if (entry.storage_mode != SecretManager::TRANSACTION_STORAGE_NAME || !entry.secret) {
			continue;
		}
		auto name = entry.secret->GetName().GetIdentifierName();
		if (!StringUtil::StartsWith(name, secret_prefix)) {
			continue;
		}
		// Another table's name can extend this one's, but then the rest is not a bare index.
		auto index = name.substr(secret_prefix.size());
		// At most 19 digits, so the index fits stoull; a longer one is no secret of ours.
		if (!index.empty() && index.size() <= 19 && index.find_first_not_of("0123456789") == string::npos &&
		    std::stoull(index) >= credential_count) {
			stale.push_back(name);
		}
	}
	for (auto &name : stale) {
		secret_manager.DropSecretByName(context, Identifier(name), OnEntryNotFound::RETURN_NULL,
		                                SecretPersistType::TRANSACTION);
	}

	tl_uc_file_list = make_shared_ptr<UCMultiFileList>(context, plan, bd.credentials, bd.catalog_name, bd.schema_name,
	                                                   bd.table_name, bd.scan_plan_endpoint);

	auto parquet_fn = CopyParquetScanFunction(context, LogicalType::VARCHAR);
	parquet_fn.get_multi_file_reader = UCMultiFileReaderFactory;

	string scan_path = bd.storage_location.empty() ? "uc://scan_plan" : bd.storage_location;
	try {
		gstate->inner_bind_data = BindParquetScan(context, parquet_fn, {Value(scan_path)});
	} catch (...) {
		// The factory only consumes the thread-local once parquet's bind reaches
		// get_multi_file_reader; if bind threw before that, clear it so the list can't be handed to
		// an unrelated later bind on this thread.
		tl_uc_file_list.reset();
		throw;
	}

	AdoptInnerScan(context, *gstate, parquet_fn, input);
	return std::move(gstate);
}

// Advertise virtual columns so DuckDB uses COLUMN_IDENTIFIER_EMPTY (not ROW_ID) for
// count(*).  Parquet and delta both understand EMPTY; neither handles ROW_ID.
static virtual_column_map_t UCScanPlanGetVirtualColumns(ClientContext &, optional_ptr<FunctionData>) {
	virtual_column_map_t result;
	result.insert(
	    make_pair(MultiFileReader::COLUMN_IDENTIFIER_FILENAME, TableColumn("filename", LogicalType::VARCHAR)));
	result.insert(
	    make_pair(MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX, TableColumn("file_index", LogicalType::UBIGINT)));
	result.insert(make_pair(COLUMN_IDENTIFIER_EMPTY, TableColumn("", LogicalType::BOOLEAN)));
	return result;
}

static unique_ptr<LocalTableFunctionState> UCScanPlanInitLocal(ExecutionContext &context, TableFunctionInitInput &input,
                                                               GlobalTableFunctionState *global_state) {
	auto &gstate = global_state->Cast<UCScanPlanGlobalState>();
	if (!gstate.inner_init_local) {
		return nullptr;
	}
	TableFunctionInitInput inner_input(gstate.inner_bind_data.get(), input.column_ids, input.projection_ids,
	                                   input.filters);
	return gstate.inner_init_local(context, inner_input, gstate.inner_global.get());
}

static void UCScanPlanScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	auto &gstate = data.global_state->Cast<UCScanPlanGlobalState>();
	if (!gstate.inner_scan) {
		return;
	}
	TableFunctionInput inner_input(gstate.inner_bind_data.get(), data.local_state, gstate.inner_global.get());
	gstate.inner_scan(context, inner_input, output);
}

// No cardinality callback: it is queried during optimization, before any plan exists, so it could
// only ever return "unknown".
static double UCScanPlanProgress(ClientContext &context, const FunctionData *bind_data,
                                 const GlobalTableFunctionState *global_state) {
	if (!global_state) {
		return -1;
	}
	auto &gstate = global_state->Cast<UCScanPlanGlobalState>();
	if (!gstate.inner_progress) {
		return -1;
	}
	return gstate.inner_progress(context, gstate.inner_bind_data.get(), gstate.inner_global.get());
}

static TableFunction MakeUCScanPlanTableFunction() {
	TableFunction func("uc_scan_plan", {}, nullptr);
	func.pushdown_complex_filter = UCScanPlanPushdownFilter;
	func.init_global = UCScanPlanInitGlobal;
	func.init_local = UCScanPlanInitLocal;
	func.function = UCScanPlanScan;
	func.get_virtual_columns = UCScanPlanGetVirtualColumns;
	func.table_scan_progress = UCScanPlanProgress;
	func.filter_pushdown = true;
	func.projection_pushdown = true;
	return func;
}

// ---------------------------------------------------------------------------
// Delta Sharing (Open Sharing) scan path
// ---------------------------------------------------------------------------

struct UCDeltaSharingBindData : public FunctionData {
	string endpoint;
	string share_name;
	string schema_name;
	string table_name;
	string token;
	//! The columns as Unity Catalog declares them. The scan's column ids index into these.
	vector<string> column_names;
	vector<LogicalType> column_types;

	unique_ptr<FunctionData> Copy() const override {
		auto result = make_uniq<UCDeltaSharingBindData>();
		result->endpoint = endpoint;
		result->share_name = share_name;
		result->schema_name = schema_name;
		result->table_name = table_name;
		result->token = token;
		result->column_names = column_names;
		result->column_types = column_types;
		return std::move(result);
	}
	bool Equals(const FunctionData &other_p) const override {
		// The token is deliberately not compared: it is a credential, not part of the scan's identity.
		auto &other = other_p.Cast<UCDeltaSharingBindData>();
		return endpoint == other.endpoint && share_name == other.share_name && schema_name == other.schema_name &&
		       table_name == other.table_name && column_names == other.column_names &&
		       column_types == other.column_types;
	}
};

struct DeltaSharingCredentials {
	string endpoint;
	string token;
	string share;
};

// Picks the delta_sharing secret for `catalog_name`. Precedence:
//   1. a secret whose SHARE equals the catalog name
//   2. a secret NAMEd after the catalog, or "__default_delta_sharing"
//   3. the only delta_sharing secret, if there is exactly one
// With several secrets and no match we throw instead of guessing: picking one arbitrarily would
// send one share's bearer token to another share's endpoint.
static bool TryFindDeltaSharingCredentials(ClientContext &context, const string &catalog_name,
                                           DeltaSharingCredentials &out) {
	auto &secret_manager = SecretManager::Get(context);
	auto transaction = CatalogTransaction::GetSystemCatalogTransaction(context);
	auto secrets = secret_manager.AllSecrets(transaction);

	vector<const KeyValueSecret *> candidates;
	for (auto &entry : secrets) {
		if (!entry.secret || entry.secret->GetType() != "delta_sharing") {
			continue;
		}
		auto *kv = dynamic_cast<const KeyValueSecret *>(entry.secret.get());
		if (kv) {
			candidates.push_back(kv);
		}
	}
	if (candidates.empty()) {
		return false;
	}

	const KeyValueSecret *chosen = nullptr;
	for (auto *kv : candidates) {
		Value share_val = kv->TryGetValue("share");
		if (!share_val.IsNull() && !share_val.ToString().empty() &&
		    StringUtil::CIEquals(share_val.ToString(), catalog_name)) {
			chosen = kv;
			break;
		}
	}
	if (!chosen) {
		for (auto *kv : candidates) {
			auto secret_name = kv->GetName().GetIdentifierName();
			if (StringUtil::CIEquals(secret_name, catalog_name) || secret_name == "__default_delta_sharing") {
				chosen = kv;
				break;
			}
		}
	}
	if (!chosen && candidates.size() == 1) {
		chosen = candidates[0];
	}
	if (!chosen) {
		throw InvalidInputException(
		    "Found %llu delta_sharing secrets but none matches catalog '%s'. Set SHARE '%s' on the intended "
		    "secret, or name the secret '%s'.",
		    candidates.size(), catalog_name, catalog_name, catalog_name);
	}

	// Secret values are already right-trimmed at CREATE SECRET time.
	Value endpoint_val = chosen->TryGetValue("endpoint");
	out.endpoint = endpoint_val.IsNull() ? "" : endpoint_val.ToString();
	Value token_val = chosen->TryGetValue("token");
	out.token = token_val.IsNull() ? "" : token_val.ToString();
	Value share_val = chosen->TryGetValue("share");
	out.share = share_val.IsNull() ? "" : share_val.ToString();
	// CREATE SECRET validates these, but a persisted secret does not pass through it again
	if (out.endpoint.empty() || out.token.empty()) {
		throw InvalidInputException("delta_sharing secret '%s' must have both an ENDPOINT and a TOKEN",
		                            chosen->GetName().GetIdentifierName());
	}
	return true;
}

namespace {

//! The presigned file lists this connection fetched in the current transaction, so that a statement scanning the
//! same shared table twice (a self-join, a UNION) issues one /query and sees one snapshot rather than two that
//! can differ. It is cleared when the transaction ends, so a later statement (including a re-executed prepared
//! one) always fetches fresh URLs.
class UCDeltaSharingFileCache : public ClientContextState {
public:
	static constexpr const char *KEY = "unity_catalog_delta_sharing_files";

	unordered_map<string, UCDeltaSharingFiles> entries;
	mutex lock;

	void TransactionCommit(MetaTransaction &transaction, ClientContext &context) override {
		Clear();
	}
	void TransactionRollback(MetaTransaction &transaction, ClientContext &context,
	                         optional_ptr<ErrorData> error) override {
		Clear();
	}

private:
	void Clear() {
		lock_guard<mutex> guard(lock);
		entries.clear();
	}
};

} // namespace

//! A cached file list is dropped (and re-fetched) once its earliest URL is this close to expiring.
static constexpr int64_t DELTA_SHARING_EXPIRY_MARGIN_MS = 60 * 1000;

static int64_t CurrentEpochMs() {
	return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch())
	    .count();
}

static vector<string> GetDeltaSharingFileUrls(ClientContext &context, const UCDeltaSharingBindData &bd) {
	auto cache = context.registered_state->GetOrCreate<UCDeltaSharingFileCache>(UCDeltaSharingFileCache::KEY);
	// The token is part of the key: the same table can list different files for different recipients.
	auto key = bd.endpoint + "\n" + bd.share_name + "\n" + bd.schema_name + "\n" + bd.table_name + "\n" + bd.token;
	{
		lock_guard<mutex> guard(cache->lock);
		auto entry = cache->entries.find(key);
		if (entry != cache->entries.end()) {
			auto expiry_ms = entry->second.min_expiration_ms;
			if (expiry_ms == 0 || expiry_ms - CurrentEpochMs() > DELTA_SHARING_EXPIRY_MARGIN_MS) {
				return entry->second.urls;
			}
			cache->entries.erase(entry);
		}
	}
	// Fetched outside the lock so a slow server does not block other statements on this connection.
	auto files = UCAPI::QueryDeltaSharingTable(context, bd.endpoint, bd.share_name, bd.schema_name, bd.table_name,
	                                           bd.token);
	lock_guard<mutex> guard(cache->lock);
	cache->entries[key] = files;
	return files.urls;
}

//! Presigned URLs carry their signature in the query string, which anyone reading an error message or a log
//! could replay until it expires. Keeps scheme, host and path, replaces everything from '?' to the end of the URL.
static string RedactPresignedUrls(const string &message) {
	auto ends_url = [](char c) {
		return isspace(static_cast<unsigned char>(c)) || c == '\'' || c == '"' || c == ')' || c == ']' || c == '>' ||
		       c == ',';
	};
	string out;
	out.reserve(message.size());
	idx_t i = 0;
	while (i < message.size()) {
		if (message.compare(i, 7, "http://") != 0 && message.compare(i, 8, "https://") != 0) {
			out += message[i++];
			continue;
		}
		idx_t end = i;
		while (end < message.size() && !ends_url(message[end])) {
			end++;
		}
		auto query = message.find('?', i);
		if (query != string::npos && query < end) {
			out.append(message, i, query - i);
			out += "?<redacted>";
		} else {
			out.append(message, i, end - i);
		}
		i = end;
	}
	return out;
}

//! Rethrows `ex` as the same exception type with presigned-URL signatures removed from its message.
[[noreturn]] static void ThrowWithRedactedUrls(const std::exception &ex) {
	ErrorData error(ex);
	ErrorData(error.Type(), RedactPresignedUrls(error.RawMessage())).Throw();
}

//! The parquet reader's "schema" option: every file is mapped onto the catalog columns by name, cast to the
//! catalog type, and a column a file does not have reads as NULL.
static Value BuildParquetSchema(const UCDeltaSharingBindData &bd) {
	vector<Value> keys;
	vector<Value> values;
	for (idx_t i = 0; i < bd.column_names.size(); i++) {
		child_list_t<Value> definition;
		definition.emplace_back("name", Value(bd.column_names[i]));
		definition.emplace_back("type", Value(bd.column_types[i].ToString()));
		definition.emplace_back("default_value", Value(LogicalType::VARCHAR));
		keys.emplace_back(bd.column_names[i]);
		values.push_back(Value::STRUCT(std::move(definition)));
	}
	auto value_type = values[0].type();
	return Value::MAP(LogicalType::VARCHAR, value_type, std::move(keys), std::move(values));
}

static unique_ptr<GlobalTableFunctionState> UCDeltaSharingInitGlobal(ClientContext &context,
                                                                     TableFunctionInitInput &input) {
	auto &bd = input.bind_data->Cast<UCDeltaSharingBindData>();
	auto gstate = make_uniq<UCScanPlanGlobalState>();

	auto file_urls = GetDeltaSharingFileUrls(context, bd);
	if (file_urls.empty()) {
		return std::move(gstate);
	}

	vector<Value> url_values;
	url_values.reserve(file_urls.size());
	for (auto &u : file_urls) {
		url_values.emplace_back(u);
	}
	// Binding reads parquet footers over the presigned URLs, so its errors can quote them.
	try {
		auto parquet_fn = CopyParquetScanFunction(context, LogicalType::LIST(LogicalType::VARCHAR));
		named_argument_map_t named_params;
		named_params["schema"] = BuildParquetSchema(bd);
		gstate->inner_bind_data = BindParquetScan(
		    context, parquet_fn, {Value::LIST(LogicalType::VARCHAR, std::move(url_values))}, std::move(named_params));
		AdoptInnerScan(context, *gstate, parquet_fn, input);
	} catch (InterruptException &) {
		throw;
	} catch (std::exception &ex) {
		ThrowWithRedactedUrls(ex);
	}
	return std::move(gstate);
}

static void UCDeltaSharingScan(ClientContext &context, TableFunctionInput &data, DataChunk &output) {
	try {
		UCScanPlanScan(context, data, output);
	} catch (InterruptException &) {
		throw;
	} catch (std::exception &ex) {
		ThrowWithRedactedUrls(ex);
	}
}

static TableFunction MakeUCDeltaSharingTableFunction() {
	TableFunction func("uc_delta_sharing", {}, nullptr);
	func.init_global = UCDeltaSharingInitGlobal;
	func.init_local = UCScanPlanInitLocal;
	func.function = UCDeltaSharingScan;
	func.get_virtual_columns = UCScanPlanGetVirtualColumns;
	func.table_scan_progress = UCScanPlanProgress;
	func.filter_pushdown = true;
	func.projection_pushdown = true;
	return func;
}

// ---------------------------------------------------------------------------
// UCTableEntry
// ---------------------------------------------------------------------------

UCTableEntry::UCTableEntry(Catalog &catalog, SchemaCatalogEntry &schema, TableInformation &table, CreateTableInfo &info)
    : TableCatalogEntry(catalog, schema, info), columns(std::move(info.columns)), table(table) {
	this->internal = false;
}

const ColumnList &UCTableEntry::GetColumns() const {
	return columns;
}

unique_ptr<BaseStatistics> UCTableEntry::GetStatistics(ClientContext &context, column_t column_id) {
	return nullptr;
}

void UCTableEntry::BindUpdateConstraints(Binder &binder, LogicalGet &, LogicalProjection &, LogicalUpdate &,
                                         ClientContext &) {
	throw NotImplementedException("BindUpdateConstraints");
}

TableFunction UCTableEntry::GetScanFunction(ClientContext &context, unique_ptr<FunctionData> &bind_data) {
	throw InternalException("UCTableEntry::GetScanFunction called without entry lookup info");
}

TableFunction UCTableEntry::GetScanFunction(ClientContext &context, unique_ptr<FunctionData> &bind_data,
                                            const EntryLookupInfo &lookup_info) {
	auto &table_data = table.table_data;
	D_ASSERT(table_data);

	// Opt-in, and skipped while this endpoint is known-unavailable (docs/sp/scan-plan-gating.md) and for a table a
	// planned scan would misread. A time-travel read takes the Delta path: the /plan request carries no version.
	if (table.ScanPlanCanRead() && table.catalog.ShouldTryScanPlan() && !lookup_info.GetAtClause()) {
		table.RefreshCredentials(context);
		auto bd = make_uniq<UCScanPlanBindData>();
		bd->catalog_name = table_data->catalog_name;
		bd->schema_name = table_data->schema_name;
		bd->table_name = table_data->name;
		bd->storage_location = table_data->storage_location;
		bd->credentials = table.catalog.credentials;
		bd->scan_plan_endpoint = table.catalog.GetIRCEndpoint();
		bd->uc_catalog = &table.catalog;
		// Capture the Delta-fallback context so the pushdown can fall back if /plan fails.
		bd->table = &table;
		bd->lookup_info = make_uniq<EntryLookupInfo>(lookup_info);
		bind_data = std::move(bd);
		return MakeUCScanPlanTableFunction();
	}

	// --- Delta Sharing (Open Sharing) path ---
	if (table_data->data_source_format == "DELTASHARING") {
		if (lookup_info.GetAtClause()) {
			throw NotImplementedException("Time travel is not yet supported for Delta Sharing table '%s'",
			                              table_data->name);
		}
		DeltaSharingCredentials ds_creds;
		if (!TryFindDeltaSharingCredentials(context, table_data->catalog_name, ds_creds)) {
			throw NotImplementedException(
			    "Table '%s' is of format 'DELTASHARING', which requires Open Sharing credentials "
			    "(CREATE SECRET (TYPE delta_sharing, ENDPOINT '...', TOKEN '...')). "
			    "Databricks-to-Databricks (D2D) shares do not expose an Open Sharing endpoint or vended credentials.",
			    table_data->name);
		}
		auto bd = make_uniq<UCDeltaSharingBindData>();
		bd->endpoint = std::move(ds_creds.endpoint);
		bd->share_name = ds_creds.share.empty() ? table_data->catalog_name : std::move(ds_creds.share);
		bd->schema_name = table_data->schema_name;
		bd->table_name = table_data->name;
		bd->token = std::move(ds_creds.token);
		for (auto &column : GetColumns().Logical()) {
			bd->column_names.push_back(column.Name().GetIdentifierName());
			bd->column_types.push_back(column.Type());
		}
		bind_data = std::move(bd);
		return MakeUCDeltaSharingTableFunction();
	}

	// --- Delta path ---
	if (table_data->data_source_format != "DELTA") {
		throw NotImplementedException("Table '%s' is of unsupported format '%s', ", table_data->name,
		                              table_data->data_source_format);
	}
	return BuildDeltaScan(context, table, lookup_info, bind_data);
}

virtual_column_map_t UCTableEntry::GetVirtualColumns() const {
	//! FIXME: requires changes in core to be able to delegate this
	return TableCatalogEntry::GetVirtualColumns();
}

vector<column_t> UCTableEntry::GetRowIdColumns() const {
	//! FIXME: requires changes in core to be able to delegate this
	return TableCatalogEntry::GetRowIdColumns();
}

TableStorageInfo UCTableEntry::GetStorageInfo(ClientContext &context) {
	TableStorageInfo result;
	// TODO fill info
	return result;
}

} // namespace duckdb
