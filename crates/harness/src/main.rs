use std::{fs, path::PathBuf};
use clap::{Parser, Subcommand};
use serde_json::json;

use mlrescurix_harness::{
    bundler::{list_bundles, verify_bundle},
    control_plane::{
        consume_directives, enqueue_directive, get_checkpoint, get_director, list_agent_events,
        list_apex_entries, list_artifacts, list_checkpoints, list_directives, list_directors,
        list_evaluations, list_kaggle_jobs, list_lineage, record_agent_event, record_lineage,
        recover_project_state, register_artifact, register_candidate, replace_apex_entries,
        save_checkpoint, update_evaluation_critic, upsert_director, ApexEntryInput,
        EnqueueDirectiveInput, RecordAgentEventInput, RecordLineageInput, RegisterArtifactInput,
        RegisterCandidateInput, SaveCheckpointInput, UpsertDirectorInput,
    },
    data_sealer::{seal_dataset, SealDataRequest, SplitStrategy},
    db::StateStore,
    evaluator::{evaluate_predictions, EvaluateRequest},
    gateway::{
        dispatch_chat, ChatRequest, CurlOpenAiTransport, ProviderConfig,
        ScriptedFixtureTransport,
    },
    kaggle_pool::{
        cancel_kernel_job, collect_kernel_output, discover_accounts, get_account,
        poll_kernel_status, submit_kernel, sync_private_dataset, KaggleTransport,
        KernelSubmitRequest, LiveKaggleCliTransport, MockKaggleTransport,
    },
    resource_guard::{
        acquire_worker_lease, probe_resources, reap_stale_leases, release_worker_lease,
    },
    web_search::run_web_search,
    Result,
};

#[derive(Parser)]
#[command(version, about = "MLRescurix v4 deterministic control spine")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    InitState {
        #[arg(long)]
        state: PathBuf,
    },
    ResourceStatus {
        #[arg(long)]
        state: PathBuf,
    },
    AcquireLease {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        role: String,
        #[arg(long)]
        ram_mb: u64,
        #[arg(long, default_value_t = 2)]
        threads: u32,
        #[arg(long, default_value = "cpu")]
        device: String,
        #[arg(long)]
        pid: Option<i64>,
        #[arg(long, default_value_t = 600_000)]
        ttl_ms: i64,
    },
    ReleaseLease {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        lease_id: String,
    },
    GatewayChat {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long, default_value = "director")]
        role: String,
        #[arg(long)]
        request_id: String,
        #[arg(long)]
        request: PathBuf,
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        base_url: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        rps: Option<f64>,
        #[arg(long)]
        mock: Option<PathBuf>,
    },
    WebSearch {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        query: String,
        #[arg(long, default_value_t = 5)]
        max_results: usize,
        #[arg(long = "forbidden-token")]
        forbidden_tokens: Vec<String>,
        #[arg(long)]
        mock: Option<PathBuf>,
    },
    SealData {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output_dir: Option<PathBuf>,
        #[arg(long)]
        target_column: String,
        #[arg(long)]
        id_column: Option<String>,
        #[arg(long)]
        group_column: Option<String>,
        #[arg(long)]
        time_column: Option<String>,
        #[arg(long, default_value = "auto")]
        strategy: String,
        #[arg(long, default_value_t = 5)]
        n_folds: usize,
        #[arg(long, default_value_t = 0.15)]
        holdout_fraction: f64,
        #[arg(long, default_value_t = 0)]
        purge_gap: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        train_file: Option<String>,
        #[arg(long, default_value_t = false)]
        fail_on_leakage: bool,
    },
    Evaluate {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        candidate_id: String,
        #[arg(long, default_value = "oof")]
        split_kind: String,
        #[arg(long)]
        metric: String,
        #[arg(long)]
        labels: PathBuf,
        #[arg(long)]
        predictions: PathBuf,
        #[arg(long)]
        train_predictions: Option<PathBuf>,
        #[arg(long)]
        custom_metric: Option<PathBuf>,
        #[arg(long)]
        positive_label: Option<String>,
        #[arg(long)]
        threshold: Option<f64>,
        #[arg(long)]
        higher_is_better: Option<bool>,
        #[arg(long)]
        latency_ms: Option<i64>,
        #[arg(long)]
        peak_rss_bytes: Option<i64>,
    },
    KaggleDiscover {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        config_dir: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        enable_secondary: bool,
    },
    KaggleSyncDataset {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        source_dir: PathBuf,
        #[arg(long)]
        account: Option<String>,
        #[arg(long, default_value_t = false)]
        allow_secondary: bool,
        #[arg(long)]
        mock: Option<PathBuf>,
    },
    KaggleSubmit {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        job_id: Option<String>,
        #[arg(long)]
        script: PathBuf,
        #[arg(long = "extra-file")]
        extra_files: Vec<PathBuf>,
        #[arg(long, default_value = "gpu")]
        accelerator: String,
        #[arg(long = "dataset")]
        dataset_sources: Vec<String>,
        #[arg(long = "competition")]
        competition_sources: Vec<String>,
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        enable_internet: bool,
        #[arg(long, default_value_t = false)]
        allow_secondary: bool,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        mock: Option<PathBuf>,
    },
    KaggleStatus {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        job_id: String,
        #[arg(long)]
        mock: Option<PathBuf>,
    },
    KaggleCollect {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        job_id: String,
        #[arg(long)]
        dest_dir: PathBuf,
        #[arg(long)]
        lease_token: Option<String>,
        #[arg(long)]
        mock: Option<PathBuf>,
    },
    KaggleCancel {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        job_id: String,
    },
    KaggleSubmitCompetition {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        account: String,
        #[arg(long)]
        competition: String,
        #[arg(long)]
        file: PathBuf,
        #[arg(long)]
        message: String,
        #[arg(long)]
        mock: Option<PathBuf>,
    },
    ReapLeases {
        #[arg(long)]
        state: PathBuf,
    },
    RecoverState {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
    },
    RegisterCandidate {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        payload: PathBuf,
    },
    ListEvaluations {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        split_kind: Option<String>,
        #[arg(long, default_value_t = 100)]
        limit: usize,
    },
    UpdateEvaluationCritic {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        eval_id: String,
        #[arg(long)]
        critic_status: String,
        #[arg(long)]
        payload: PathBuf,
    },
    UpsertDirector {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        payload: PathBuf,
    },
    GetDirector {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        director_id: String,
    },
    ListDirectors {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
    },
    EnqueueDirective {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        payload: PathBuf,
    },
    ConsumeDirectives {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        director_id: String,
        #[arg(long)]
        epoch: i64,
    },
    ListDirectives {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        director_id: String,
    },
    RecordEvent {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        payload: PathBuf,
    },
    ListEvents {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        director_id: Option<String>,
        #[arg(long, default_value_t = 50)]
        limit: usize,
    },
    SaveCheckpoint {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        payload: PathBuf,
    },
    GetCheckpoint {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        checkpoint_id: String,
    },
    ListCheckpoints {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        director_id: Option<String>,
    },
    RegisterArtifact {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        payload: PathBuf,
    },
    ListArtifacts {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        kind: Option<String>,
    },
    RecordLineage {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        payload: PathBuf,
    },
    ListLineage {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
    },
    ReplaceApex {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
        #[arg(long)]
        payload: PathBuf,
    },
    ListApex {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
    },
    ListKaggleJobs {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: String,
    },
    VerifyBundle {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        bundle_dir: PathBuf,
        #[arg(long)]
        project: Option<String>,
    },
    ListBundles {
        #[arg(long)]
        state: PathBuf,
        #[arg(long)]
        project: Option<String>,
    },
    Capabilities,
}

fn read_payload<T: serde::de::DeserializeOwned>(path: &std::path::Path) -> Result<T> {
    let bytes = fs::read(path).map_err(|e| format!("cannot read payload {}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("invalid payload JSON {}: {e}", path.display()))
}

fn print_json<T: serde::Serialize>(value: &T) -> Result<()> {
    println!(
        "{}",
        serde_json::to_string_pretty(value).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn make_kaggle_transport(mock: Option<PathBuf>) -> Result<Box<dyn KaggleTransport>> {
    if let Some(p) = mock {
        Ok(Box::new(MockKaggleTransport::from_file(&p)?))
    } else {
        Ok(Box::new(LiveKaggleCliTransport))
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::InitState { state } => {
            let store = StateStore::init(&state)?;
            print_json(&json!({
                "initialized": true,
                "state_dir": store.state_dir,
                "db_path": store.db_path,
                "schema_version": mlrescurix_harness::db::SCHEMA_VERSION,
                "control_plane_version": mlrescurix_harness::db::CONTROL_PLANE_SCHEMA_VERSION,
            }))
        }
        Command::ResourceStatus { state } => {
            let store = StateStore::open(&state)?;
            let res = probe_resources(&store)?;
            print_json(&res)
        }
        Command::AcquireLease {
            state,
            project,
            role,
            ram_mb,
            threads,
            device,
            pid,
            ttl_ms,
        } => {
            let store = StateStore::open(&state)?;
            let lease = acquire_worker_lease(
                &store,
                &project,
                &role,
                ram_mb,
                threads,
                &device,
                pid,
                ttl_ms,
            )?;
            print_json(&lease)
        }
        Command::ReleaseLease { state, lease_id } => {
            let store = StateStore::open(&state)?;
            let released = release_worker_lease(&store, &lease_id)?;
            print_json(&json!({ "lease_id": lease_id, "released": released }))
        }
        Command::GatewayChat {
            state,
            project,
            role,
            request_id,
            request,
            provider,
            base_url,
            model,
            rps,
            mock,
        } => {
            let store = StateStore::open(&state)?;
            let req_bytes = fs::read(&request).map_err(|e| format!("cannot read request: {e}"))?;
            let chat_req: ChatRequest = serde_json::from_slice(&req_bytes)
                .map_err(|e| format!("invalid request JSON: {e}"))?;
            let resp = if let Some(mock_path) = mock {
                let mock_bytes =
                    fs::read(&mock_path).map_err(|e| format!("cannot read mock file: {e}"))?;
                let responses: Vec<mlrescurix_harness::gateway::ChatResponse> =
                    serde_json::from_slice(&mock_bytes)
                        .map_err(|e| format!("invalid mock JSON: {e}"))?;
                let fixture = ScriptedFixtureTransport::new(responses);
                dispatch_chat(&store, &project, &role, &request_id, &chat_req, &fixture)?
            } else {
                let cfg = ProviderConfig::from_env_and_files(provider, base_url, model, None, rps)?;
                let transport = CurlOpenAiTransport::new(cfg);
                dispatch_chat(&store, &project, &role, &request_id, &chat_req, &transport)?
            };
            print_json(&resp)
        }
        Command::WebSearch {
            state,
            project,
            query,
            max_results,
            forbidden_tokens,
            mock,
        } => {
            let store = StateStore::open(&state)?;
            let res = run_web_search(
                &store,
                &project,
                &query,
                &forbidden_tokens,
                max_results,
                mock.as_deref(),
            )?;
            print_json(&res)
        }
        Command::SealData {
            state,
            project,
            input,
            output_dir,
            target_column,
            id_column,
            group_column,
            time_column,
            strategy,
            n_folds,
            holdout_fraction,
            purge_gap,
            seed,
            train_file,
            fail_on_leakage,
        } => {
            let store = StateStore::open(&state)?;
            let rec = seal_dataset(
                &store,
                &SealDataRequest {
                    project_id: project,
                    input_path: input,
                    output_dir,
                    target_column,
                    id_column,
                    group_column,
                    time_column,
                    strategy: SplitStrategy::parse(&strategy)?,
                    n_folds,
                    holdout_fraction,
                    purge_gap,
                    seed,
                    train_file,
                    fail_on_leakage,
                    max_bytes: None,
                },
            )?;
            print_json(&rec)
        }
        Command::Evaluate {
            state,
            project,
            candidate_id,
            split_kind,
            metric,
            labels,
            predictions,
            train_predictions,
            custom_metric,
            positive_label,
            threshold,
            higher_is_better,
            latency_ms,
            peak_rss_bytes,
        } => {
            let store = StateStore::open(&state)?;
            let rec = evaluate_predictions(
                &store,
                &EvaluateRequest {
                    project_id: project,
                    candidate_id,
                    split_kind,
                    metric_name: metric,
                    labels_path: labels,
                    predictions_path: predictions,
                    train_predictions_path: train_predictions,
                    custom_metric_path: custom_metric,
                    positive_label,
                    threshold,
                    higher_is_better,
                    latency_ms,
                    peak_rss_bytes,
                },
            )?;
            print_json(&rec)
        }
        Command::KaggleDiscover {
            state,
            config_dir,
            enable_secondary,
        } => {
            let store = StateStore::open(&state)?;
            let accts = discover_accounts(&store, config_dir.as_deref(), enable_secondary)?;
            print_json(&json!({ "accounts": accts }))
        }
        Command::KaggleSyncDataset {
            state,
            source_dir,
            account,
            allow_secondary,
            mock,
        } => {
            let store = StateStore::open(&state)?;
            let transport = make_kaggle_transport(mock)?;
            let rec = sync_private_dataset(
                &store,
                transport.as_ref(),
                &source_dir,
                account.as_deref(),
                allow_secondary,
            )?;
            print_json(&rec)
        }
        Command::KaggleSubmit {
            state,
            project,
            job_id,
            script,
            extra_files,
            accelerator,
            dataset_sources,
            competition_sources,
            enable_internet,
            allow_secondary,
            title,
            mock,
        } => {
            let store = StateStore::open(&state)?;
            let transport = make_kaggle_transport(mock)?;
            let rec = submit_kernel(
                &store,
                transport.as_ref(),
                &KernelSubmitRequest {
                    project_id: project,
                    job_id,
                    script_path: script,
                    extra_files,
                    accelerator,
                    dataset_sources,
                    competition_sources,
                    enable_internet,
                    allow_secondary,
                    title,
                },
            )?;
            print_json(&rec)
        }
        Command::KaggleStatus {
            state,
            job_id,
            mock,
        } => {
            let store = StateStore::open(&state)?;
            let transport = make_kaggle_transport(mock)?;
            let rec = poll_kernel_status(&store, transport.as_ref(), &job_id)?;
            print_json(&rec)
        }
        Command::KaggleCollect {
            state,
            job_id,
            dest_dir,
            lease_token,
            mock,
        } => {
            let store = StateStore::open(&state)?;
            let transport = make_kaggle_transport(mock)?;
            let rec = collect_kernel_output(
                &store,
                transport.as_ref(),
                &job_id,
                &dest_dir,
                lease_token.as_deref(),
            )?;
            print_json(&rec)
        }
        Command::KaggleCancel { state, job_id } => {
            let store = StateStore::open(&state)?;
            let rec = cancel_kernel_job(&store, &job_id)?;
            print_json(&rec)
        }
        Command::KaggleSubmitCompetition {
            state,
            account,
            competition,
            file,
            message,
            mock,
        } => {
            let store = StateStore::open(&state)?;
            let acct = get_account(&store, &account)?
                .ok_or_else(|| format!("Kaggle account '{account}' not found"))?;
            let transport = make_kaggle_transport(mock)?;
            let resp = transport.submit_competition(&acct, &competition, &file, &message)?;
            print_json(&json!({ "submitted": true, "account": account, "competition": competition, "response": resp }))
        }
        Command::ReapLeases { state } => {
            let store = StateStore::open(&state)?;
            let reaped = reap_stale_leases(&store)?;
            print_json(&json!({ "reaped_leases": reaped }))
        }
        Command::RecoverState { state, project } => {
            let store = StateStore::open(&state)?;
            let snap = recover_project_state(&store, &project)?;
            print_json(&snap)
        }
        Command::RegisterCandidate { state, payload } => {
            let store = StateStore::open(&state)?;
            let input: RegisterCandidateInput = read_payload(&payload)?;
            let rec = register_candidate(&store, &input)?;
            print_json(&rec)
        }
        Command::ListEvaluations {
            state,
            project,
            split_kind,
            limit,
        } => {
            let store = StateStore::open(&state)?;
            let rows = list_evaluations(&store, &project, split_kind.as_deref(), limit)?;
            print_json(&json!({ "evaluations": rows }))
        }
        Command::UpdateEvaluationCritic {
            state,
            eval_id,
            critic_status,
            payload,
        } => {
            let store = StateStore::open(&state)?;
            let critic_json: serde_json::Value = read_payload(&payload)?;
            let updated = update_evaluation_critic(&store, &eval_id, &critic_status, &critic_json)?;
            print_json(&json!({ "eval_id": eval_id, "updated": updated, "critic_status": critic_status }))
        }
        Command::UpsertDirector { state, payload } => {
            let store = StateStore::open(&state)?;
            let input: UpsertDirectorInput = read_payload(&payload)?;
            let rec = upsert_director(&store, &input)?;
            print_json(&rec)
        }
        Command::GetDirector { state, director_id } => {
            let store = StateStore::open(&state)?;
            let rec = get_director(&store, &director_id)?;
            print_json(&rec)
        }
        Command::ListDirectors { state, project } => {
            let store = StateStore::open(&state)?;
            let rows = list_directors(&store, &project)?;
            print_json(&json!({ "directors": rows }))
        }
        Command::EnqueueDirective { state, payload } => {
            let store = StateStore::open(&state)?;
            let input: EnqueueDirectiveInput = read_payload(&payload)?;
            let rec = enqueue_directive(&store, &input)?;
            print_json(&rec)
        }
        Command::ConsumeDirectives {
            state,
            director_id,
            epoch,
        } => {
            let store = StateStore::open(&state)?;
            let rows = consume_directives(&store, &director_id, epoch)?;
            print_json(&json!({ "directives": rows }))
        }
        Command::ListDirectives { state, director_id } => {
            let store = StateStore::open(&state)?;
            let rows = list_directives(&store, &director_id)?;
            print_json(&json!({ "directives": rows }))
        }
        Command::RecordEvent { state, payload } => {
            let store = StateStore::open(&state)?;
            let input: RecordAgentEventInput = read_payload(&payload)?;
            let rec = record_agent_event(&store, &input)?;
            print_json(&rec)
        }
        Command::ListEvents {
            state,
            project,
            director_id,
            limit,
        } => {
            let store = StateStore::open(&state)?;
            let rows = list_agent_events(&store, &project, director_id.as_deref(), limit)?;
            print_json(&json!({ "events": rows }))
        }
        Command::SaveCheckpoint { state, payload } => {
            let store = StateStore::open(&state)?;
            let input: SaveCheckpointInput = read_payload(&payload)?;
            let rec = save_checkpoint(&store, &input)?;
            print_json(&rec)
        }
        Command::GetCheckpoint {
            state,
            checkpoint_id,
        } => {
            let store = StateStore::open(&state)?;
            let rec = get_checkpoint(&store, &checkpoint_id)?;
            print_json(&rec)
        }
        Command::ListCheckpoints {
            state,
            project,
            director_id,
        } => {
            let store = StateStore::open(&state)?;
            let rows = list_checkpoints(&store, &project, director_id.as_deref())?;
            print_json(&json!({ "checkpoints": rows }))
        }
        Command::RegisterArtifact { state, payload } => {
            let store = StateStore::open(&state)?;
            let input: RegisterArtifactInput = read_payload(&payload)?;
            let rec = register_artifact(&store, &input)?;
            print_json(&rec)
        }
        Command::ListArtifacts {
            state,
            project,
            kind,
        } => {
            let store = StateStore::open(&state)?;
            let rows = list_artifacts(&store, &project, kind.as_deref())?;
            print_json(&json!({ "artifacts": rows }))
        }
        Command::RecordLineage { state, payload } => {
            let store = StateStore::open(&state)?;
            let input: RecordLineageInput = read_payload(&payload)?;
            let rec = record_lineage(&store, &input)?;
            print_json(&rec)
        }
        Command::ListLineage { state, project } => {
            let store = StateStore::open(&state)?;
            let rows = list_lineage(&store, &project)?;
            print_json(&json!({ "lineage": rows }))
        }
        Command::ReplaceApex {
            state,
            project,
            payload,
        } => {
            let store = StateStore::open(&state)?;
            let entries: Vec<ApexEntryInput> = read_payload(&payload)?;
            let rows = replace_apex_entries(&store, &project, &entries)?;
            print_json(&json!({ "apex": rows }))
        }
        Command::ListApex { state, project } => {
            let store = StateStore::open(&state)?;
            let rows = list_apex_entries(&store, &project)?;
            print_json(&json!({ "apex": rows }))
        }
        Command::ListKaggleJobs { state, project } => {
            let store = StateStore::open(&state)?;
            let rows = list_kaggle_jobs(&store, &project)?;
            print_json(&json!({ "kaggle_jobs": rows }))
        }
        Command::VerifyBundle {
            state,
            bundle_dir,
            project,
        } => {
            let store = StateStore::open(&state)?;
            let receipt = verify_bundle(&store, &bundle_dir, project.as_deref())?;
            print_json(&receipt)
        }
        Command::ListBundles { state, project } => {
            let store = StateStore::open(&state)?;
            let rows = list_bundles(&store, project.as_deref())?;
            print_json(&json!({ "bundles": rows }))
        }
        Command::Capabilities => print_json(&json!({
            "version": "4.0.0-alpha.4",
            "schema_version": mlrescurix_harness::db::SCHEMA_VERSION,
            "control_plane_version": mlrescurix_harness::db::CONTROL_PLANE_SCHEMA_VERSION,
            "providers": ["deploy", "deepseek", "openrouter", "openai_compatible"],
            "web_search": ["deepseek_tools_search", "deepseek_web_search"],
            "features": [
                "sqlite_wal_state",
                "sqlite_v5_control_plane",
                "sliding_window_rate_limiter",
                "outbound_privacy_filter",
                "host_resource_guardian",
                "native_tool_calls",
                "data_sealer_lockbox",
                "authoritative_evaluator",
                "kaggle_cloud_gpu_pool",
                "bundle_v3_verifier"
            ]
        })),
    }
}

fn main() {
    if let Err(err) = run() {
        eprintln!("mlrescurix-harness error: {err}");
        std::process::exit(1);
    }
}
