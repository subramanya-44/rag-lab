# RAG-Lab Failure Diagnostics

Generated: `2026-12-21T11:33:03.887051+00:00` across 40 queries.

Failure stages:
- `RETRIEVAL_MISS`: Ground-truth span absent from top-25 candidate pool.
- `RANKING_MISS`: Found in top-25 pool, dropped below top-5 cutoff.
- `CONTEXT_BUDGET_DROP`: Present in top-5, evicted by `MAX_CONTEXT_TOKENS`.
- `GENERATION_MISS`: In prompt context, but citation check or key terms failed.
- `FALSE_ABSTENTION`: Answerable query incorrectly refused.
- `FALSE_ANSWER`: Unanswerable query answered instead of abstaining.

## L1: Naive (Dense Only) (25 failures)

Summary: `FALSE_ANSWER`: 10, `GENERATION_MISS`: 1, `RANKING_MISS`: 13, `RETRIEVAL_MISS`: 1

| Query ID | Category | Stage | Query | Detail |
| :--- | :--- | :---: | :--- | :--- |
| `ex-04` | `exact_keyword` | `RANKING_MISS` | What does error HL-3019 indicate during half-open recovery? | Found in top-25 pool but ranked below top-5: helios/circuit_breaker.py:82-92 |
| `ex-09` | `exact_keyword` | `RANKING_MISS` | Which error code triggers when queue depth hits capacity and what HTTP status maps to it? | Found in top-25 pool but ranked below top-5: docs/api_reference.md:32-45 |
| `ex-10` | `exact_keyword` | `RANKING_MISS` | What is the dead-letter queue name in v3 and which error code logs routing there? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:148-157 |
| `sem-01` | `semantic_conceptual` | `RETRIEVAL_MISS` | How does Helios prevent duplicate side effects when a client retries a timed-out job submission? | Missed in top-25 candidate pool: helios/scheduler.py:79-90 |
| `sem-03` | `semantic_conceptual` | `RANKING_MISS` | How does a lagging worker get stopped from overwriting results after another worker takes over its job? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:128-147 |
| `sem-05` | `semantic_conceptual` | `RANKING_MISS` | How does the observability pipeline avoid dropping rare slow requests while keeping storage costs low? | Found in top-25 pool but ranked below top-5: docs/performance_tuning.md:17-27, helios/telemetry.py:47-65 |
| `sem-08` | `semantic_conceptual` | `RANKING_MISS` | How do cryptographic signatures resist byte-by-byte forgery timing attacks? | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:102-108 |
| `sem-10` | `semantic_conceptual` | `RANKING_MISS` | How does Helios partition tenants across nodes without looking up a central routing directory? | Found in top-25 pool but ranked below top-5: helios/storage.py:38-44 |
| `ms-02` | `multi_section` | `GENERATION_MISS` | How do circuit breaker thresholds in code align with the recovery steps when HL-3012 fires? | Answer missed all expected key terms: 50%, 20, 15, half_open |
| `ms-03` | `multi_section` | `RANKING_MISS` | What happens to audit log retention across subscription tiers in both config.py and the security model? | Found in top-25 pool but ranked below top-5: helios/config.py:36-70 |
| `ms-04` | `multi_section` | `RANKING_MISS` | Connect the WAL corruption detection logic in storage.py with the ADR rationale and incident remediation. | Found in top-25 pool but ranked below top-5: docs/incident_runbook.md:38-50 |
| `ms-06` | `multi_section` | `RANKING_MISS` | How do payload limits differ by plan tier and where are they enforced for performance and API calls? | Found in top-25 pool but ranked below top-5: docs/performance_tuning.md:7-15 |
| `ms-07` | `multi_section` | `RANKING_MISS` | Trace how bearer token expiration and clock skew tolerance are defined in code and documented in the API reference. | Found in top-25 pool but ranked below top-5: docs/api_reference.md:12-16 |
| `ms-08` | `multi_section` | `RANKING_MISS` | What storage directory, fsync setting, and disk watermark must align between deployment_guide and ADR-004? | Found in top-25 pool but ranked below top-5: docs/deployment_guide.md:7-18, docs/adr_004_wal_compaction.md:25-41 |
| `ms-09` | `multi_section` | `RANKING_MISS` | How do exponential backoff settings in scheduler.py match the client retry guidance in api_reference.md? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:17-23 |
| `un-01` | `unanswerable` | `FALSE_ANSWER` | What is the remediation procedure for error code HL-9999? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/migration_v2_to_v3.md:19-27]). |
| `un-02` | `unanswerable` | `FALSE_ANSWER` | How do I configure Stripe webhook billing retries in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:1-18]). |
| `un-03` | `unanswerable` | `FALSE_ANSWER` | Does Helios support GraphQL subscriptions over WebSockets? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/architecture.md:1-9]). |
| `un-04` | `unanswerable` | `FALSE_ANSWER` | How do you enable CUDA GPU scheduling for machine learning tasks in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/performance_tuning.md:1-9]). |
| `un-05` | `unanswerable` | `FALSE_ANSWER` | What is the MSI command-line flag to install Helios as a Windows background service? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:1-18]). |
| `un-06` | `unanswerable` | `FALSE_ANSWER` | How does Helios synchronize conflicting multi-region state using CRDTs? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/architecture.md:1-9]). |
| `un-07` | `unanswerable` | `FALSE_ANSWER` | What causes error HL-7712 in the Apache Kafka connector? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/migration_v2_to_v3.md:8-10]). |
| `un-08` | `unanswerable` | `FALSE_ANSWER` | How do I configure SAML 2.0 single sign-on with Okta in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:80-93]). |
| `un-09` | `unanswerable` | `FALSE_ANSWER` | What is the monthly price in USD for the Enterprise plan HL-TIER-ENT? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:50-66]). |
| `un-10` | `unanswerable` | `FALSE_ANSWER` | How do I configure Redis Sentinel failover for Helios session storage? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/deployment_guide.md:26-35]). |

## L2: Parent-Child AST (22 failures)

Summary: `FALSE_ANSWER`: 10, `GENERATION_MISS`: 1, `RANKING_MISS`: 10, `RETRIEVAL_MISS`: 1

| Query ID | Category | Stage | Query | Detail |
| :--- | :--- | :---: | :--- | :--- |
| `ex-04` | `exact_keyword` | `RANKING_MISS` | What does error HL-3019 indicate during half-open recovery? | Found in top-25 pool but ranked below top-5: helios/circuit_breaker.py:82-92 |
| `ex-10` | `exact_keyword` | `RANKING_MISS` | What is the dead-letter queue name in v3 and which error code logs routing there? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:148-157 |
| `sem-01` | `semantic_conceptual` | `RETRIEVAL_MISS` | How does Helios prevent duplicate side effects when a client retries a timed-out job submission? | Missed in top-25 candidate pool: helios/scheduler.py:79-90 |
| `sem-03` | `semantic_conceptual` | `RANKING_MISS` | How does a lagging worker get stopped from overwriting results after another worker takes over its job? | Found in top-25 pool but ranked below top-5: docs/architecture.md:14-22 |
| `sem-05` | `semantic_conceptual` | `RANKING_MISS` | How does the observability pipeline avoid dropping rare slow requests while keeping storage costs low? | Found in top-25 pool but ranked below top-5: docs/performance_tuning.md:17-27 |
| `sem-08` | `semantic_conceptual` | `RANKING_MISS` | How do cryptographic signatures resist byte-by-byte forgery timing attacks? | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:102-108 |
| `sem-10` | `semantic_conceptual` | `RANKING_MISS` | How does Helios partition tenants across nodes without looking up a central routing directory? | Found in top-25 pool but ranked below top-5: helios/storage.py:38-44 |
| `ms-02` | `multi_section` | `GENERATION_MISS` | How do circuit breaker thresholds in code align with the recovery steps when HL-3012 fires? | Answer missed all expected key terms: 50%, 20, 15, half_open |
| `ms-04` | `multi_section` | `RANKING_MISS` | Connect the WAL corruption detection logic in storage.py with the ADR rationale and incident remediation. | Found in top-25 pool but ranked below top-5: docs/incident_runbook.md:38-50 |
| `ms-06` | `multi_section` | `RANKING_MISS` | How do payload limits differ by plan tier and where are they enforced for performance and API calls? | Found in top-25 pool but ranked below top-5: docs/performance_tuning.md:7-15 |
| `ms-07` | `multi_section` | `RANKING_MISS` | Trace how bearer token expiration and clock skew tolerance are defined in code and documented in the API reference. | Found in top-25 pool but ranked below top-5: docs/api_reference.md:12-16 |
| `ms-08` | `multi_section` | `RANKING_MISS` | What storage directory, fsync setting, and disk watermark must align between deployment_guide and ADR-004? | Found in top-25 pool but ranked below top-5: docs/deployment_guide.md:7-18, docs/adr_004_wal_compaction.md:25-41 |
| `un-01` | `unanswerable` | `FALSE_ANSWER` | What is the remediation procedure for error code HL-9999? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/incident_runbook.md:37-42]). |
| `un-02` | `unanswerable` | `FALSE_ANSWER` | How do I configure Stripe webhook billing retries in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:1-20]). |
| `un-03` | `unanswerable` | `FALSE_ANSWER` | Does Helios support GraphQL subscriptions over WebSockets? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:1-4]). |
| `un-04` | `unanswerable` | `FALSE_ANSWER` | How do you enable CUDA GPU scheduling for machine learning tasks in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:73-113]). |
| `un-05` | `unanswerable` | `FALSE_ANSWER` | What is the MSI command-line flag to install Helios as a Windows background service? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:73-113]). |
| `un-06` | `unanswerable` | `FALSE_ANSWER` | How does Helios synchronize conflicting multi-region state using CRDTs? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/architecture.md:13-20]). |
| `un-07` | `unanswerable` | `FALSE_ANSWER` | What causes error HL-7712 in the Apache Kafka connector? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/storage.py:1-20]). |
| `un-08` | `unanswerable` | `FALSE_ANSWER` | How do I configure SAML 2.0 single sign-on with Okta in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:1-20]). |
| `un-09` | `unanswerable` | `FALSE_ANSWER` | What is the monthly price in USD for the Enterprise plan HL-TIER-ENT? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/security_model.md:23-30]). |
| `un-10` | `unanswerable` | `FALSE_ANSWER` | How do I configure Redis Sentinel failover for Helios session storage? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/incident_runbook.md:43-47]). |

## L3: Hybrid (Dense + BM25 RRF) (20 failures)

Summary: `FALSE_ANSWER`: 10, `GENERATION_MISS`: 1, `RANKING_MISS`: 8, `RETRIEVAL_MISS`: 1

| Query ID | Category | Stage | Query | Detail |
| :--- | :--- | :---: | :--- | :--- |
| `ex-10` | `exact_keyword` | `RANKING_MISS` | What is the dead-letter queue name in v3 and which error code logs routing there? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:148-157 |
| `sem-01` | `semantic_conceptual` | `RETRIEVAL_MISS` | How does Helios prevent duplicate side effects when a client retries a timed-out job submission? | Missed in top-25 candidate pool: helios/scheduler.py:79-90 |
| `sem-03` | `semantic_conceptual` | `RANKING_MISS` | How does a lagging worker get stopped from overwriting results after another worker takes over its job? | Found in top-25 pool but ranked below top-5: docs/architecture.md:14-22 |
| `sem-05` | `semantic_conceptual` | `RANKING_MISS` | How does the observability pipeline avoid dropping rare slow requests while keeping storage costs low? | Found in top-25 pool but ranked below top-5: docs/performance_tuning.md:17-27 |
| `sem-08` | `semantic_conceptual` | `RANKING_MISS` | How do cryptographic signatures resist byte-by-byte forgery timing attacks? | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:102-108 |
| `sem-10` | `semantic_conceptual` | `RANKING_MISS` | How does Helios partition tenants across nodes without looking up a central routing directory? | Found in top-25 pool but ranked below top-5: helios/storage.py:38-44 |
| `ms-02` | `multi_section` | `GENERATION_MISS` | How do circuit breaker thresholds in code align with the recovery steps when HL-3012 fires? | Answer missed all expected key terms: 50%, 20, 15, half_open |
| `ms-04` | `multi_section` | `RANKING_MISS` | Connect the WAL corruption detection logic in storage.py with the ADR rationale and incident remediation. | Found in top-25 pool but ranked below top-5: docs/adr_004_wal_compaction.md:20-34, docs/incident_runbook.md:38-50 |
| `ms-08` | `multi_section` | `RANKING_MISS` | What storage directory, fsync setting, and disk watermark must align between deployment_guide and ADR-004? | Found in top-25 pool but ranked below top-5: docs/deployment_guide.md:7-18, docs/adr_004_wal_compaction.md:25-41 |
| `ms-10` | `multi_section` | `RANKING_MISS` | Explain how rollback from v3 to v2 interacts with HLW3 WAL magic bytes and idempotent replay. | Found in top-25 pool but ranked below top-5: helios/storage.py:14-19 |
| `un-01` | `unanswerable` | `FALSE_ANSWER` | What is the remediation procedure for error code HL-9999? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:31-42]). |
| `un-02` | `unanswerable` | `FALSE_ANSWER` | How do I configure Stripe webhook billing retries in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/migration_v2_to_v3.md:12-20]). |
| `un-03` | `unanswerable` | `FALSE_ANSWER` | Does Helios support GraphQL subscriptions over WebSockets? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:1-4]). |
| `un-04` | `unanswerable` | `FALSE_ANSWER` | How do you enable CUDA GPU scheduling for machine learning tasks in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:73-113]). |
| `un-05` | `unanswerable` | `FALSE_ANSWER` | What is the MSI command-line flag to install Helios as a Windows background service? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:1-4]). |
| `un-06` | `unanswerable` | `FALSE_ANSWER` | How does Helios synchronize conflicting multi-region state using CRDTs? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/architecture.md:1-4]). |
| `un-07` | `unanswerable` | `FALSE_ANSWER` | What causes error HL-7712 in the Apache Kafka connector? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:31-42]). |
| `un-08` | `unanswerable` | `FALSE_ANSWER` | How do I configure SAML 2.0 single sign-on with Okta in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/incident_runbook.md:43-47]). |
| `un-09` | `unanswerable` | `FALSE_ANSWER` | What is the monthly price in USD for the Enterprise plan HL-TIER-ENT? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/security_model.md:23-30]). |
| `un-10` | `unanswerable` | `FALSE_ANSWER` | How do I configure Redis Sentinel failover for Helios session storage? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/incident_runbook.md:43-47]). |

## L4: Contextual Hybrid (18 failures)

Summary: `FALSE_ANSWER`: 10, `GENERATION_MISS`: 1, `RANKING_MISS`: 6, `RETRIEVAL_MISS`: 1

| Query ID | Category | Stage | Query | Detail |
| :--- | :--- | :---: | :--- | :--- |
| `ex-08` | `exact_keyword` | `RANKING_MISS` | What is TOKEN_ROTATION_GRACE_S and what error occurs after a key exits the grace window? | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:14-22 |
| `ex-10` | `exact_keyword` | `RANKING_MISS` | What is the dead-letter queue name in v3 and which error code logs routing there? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:148-157 |
| `sem-01` | `semantic_conceptual` | `RETRIEVAL_MISS` | How does Helios prevent duplicate side effects when a client retries a timed-out job submission? | Missed in top-25 candidate pool: helios/scheduler.py:79-90 |
| `sem-03` | `semantic_conceptual` | `RANKING_MISS` | How does a lagging worker get stopped from overwriting results after another worker takes over its job? | Found in top-25 pool but ranked below top-5: docs/architecture.md:14-22 |
| `sem-05` | `semantic_conceptual` | `GENERATION_MISS` | How does the observability pipeline avoid dropping rare slow requests while keeping storage costs low? | Answer missed all expected key terms: TailSampler, 250, 5% |
| `sem-10` | `semantic_conceptual` | `RANKING_MISS` | How does Helios partition tenants across nodes without looking up a central routing directory? | Found in top-25 pool but ranked below top-5: helios/storage.py:38-44 |
| `ms-07` | `multi_section` | `RANKING_MISS` | Trace how bearer token expiration and clock skew tolerance are defined in code and documented in the API reference. | Found in top-25 pool but ranked below top-5: docs/api_reference.md:12-16 |
| `ms-08` | `multi_section` | `RANKING_MISS` | What storage directory, fsync setting, and disk watermark must align between deployment_guide and ADR-004? | Found in top-25 pool but ranked below top-5: docs/deployment_guide.md:7-18 |
| `un-01` | `unanswerable` | `FALSE_ANSWER` | What is the remediation procedure for error code HL-9999? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/incident_runbook.md:37-42]). |
| `un-02` | `unanswerable` | `FALSE_ANSWER` | How do I configure Stripe webhook billing retries in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:73-113]). |
| `un-03` | `unanswerable` | `FALSE_ANSWER` | Does Helios support GraphQL subscriptions over WebSockets? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:1-4]). |
| `un-04` | `unanswerable` | `FALSE_ANSWER` | How do you enable CUDA GPU scheduling for machine learning tasks in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:73-113]). |
| `un-05` | `unanswerable` | `FALSE_ANSWER` | What is the MSI command-line flag to install Helios as a Windows background service? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:18-24]). |
| `un-06` | `unanswerable` | `FALSE_ANSWER` | How does Helios synchronize conflicting multi-region state using CRDTs? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/architecture.md:13-20]). |
| `un-07` | `unanswerable` | `FALSE_ANSWER` | What causes error HL-7712 in the Apache Kafka connector? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:31-42]). |
| `un-08` | `unanswerable` | `FALSE_ANSWER` | How do I configure SAML 2.0 single sign-on with Okta in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/auth_tokens.py:39-71]). |
| `un-09` | `unanswerable` | `FALSE_ANSWER` | What is the monthly price in USD for the Enterprise plan HL-TIER-ENT? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:38-69]). |
| `un-10` | `unanswerable` | `FALSE_ANSWER` | How do I configure Redis Sentinel failover for Helios session storage? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/adr_004_wal_compaction.md:7-14]). |

## L5: Contextual + Reranker (20 failures)

Summary: `FALSE_ANSWER`: 10, `GENERATION_MISS`: 1, `RANKING_MISS`: 8, `RETRIEVAL_MISS`: 1

| Query ID | Category | Stage | Query | Detail |
| :--- | :--- | :---: | :--- | :--- |
| `ex-04` | `exact_keyword` | `RANKING_MISS` | What does error HL-3019 indicate during half-open recovery? | Found in top-25 pool but ranked below top-5: helios/circuit_breaker.py:82-92 |
| `ex-08` | `exact_keyword` | `RANKING_MISS` | What is TOKEN_ROTATION_GRACE_S and what error occurs after a key exits the grace window? | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:92-103 |
| `ex-10` | `exact_keyword` | `RANKING_MISS` | What is the dead-letter queue name in v3 and which error code logs routing there? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:148-157 |
| `sem-01` | `semantic_conceptual` | `RETRIEVAL_MISS` | How does Helios prevent duplicate side effects when a client retries a timed-out job submission? | Missed in top-25 candidate pool: helios/scheduler.py:79-90 |
| `sem-03` | `semantic_conceptual` | `RANKING_MISS` | How does a lagging worker get stopped from overwriting results after another worker takes over its job? | Found in top-25 pool but ranked below top-5: docs/architecture.md:14-22 |
| `sem-05` | `semantic_conceptual` | `GENERATION_MISS` | How does the observability pipeline avoid dropping rare slow requests while keeping storage costs low? | Answer missed all expected key terms: TailSampler, 250, 5% |
| `sem-10` | `semantic_conceptual` | `RANKING_MISS` | How does Helios partition tenants across nodes without looking up a central routing directory? | Found in top-25 pool but ranked below top-5: helios/storage.py:38-44 |
| `ms-04` | `multi_section` | `RANKING_MISS` | Connect the WAL corruption detection logic in storage.py with the ADR rationale and incident remediation. | Found in top-25 pool but ranked below top-5: docs/adr_004_wal_compaction.md:20-34 |
| `ms-08` | `multi_section` | `RANKING_MISS` | What storage directory, fsync setting, and disk watermark must align between deployment_guide and ADR-004? | Found in top-25 pool but ranked below top-5: docs/deployment_guide.md:7-18 |
| `ms-10` | `multi_section` | `RANKING_MISS` | Explain how rollback from v3 to v2 interacts with HLW3 WAL magic bytes and idempotent replay. | Found in top-25 pool but ranked below top-5: helios/storage.py:14-19 |
| `un-01` | `unanswerable` | `FALSE_ANSWER` | What is the remediation procedure for error code HL-9999? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/incident_runbook.md:37-42]). |
| `un-02` | `unanswerable` | `FALSE_ANSWER` | How do I configure Stripe webhook billing retries in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:73-113]). |
| `un-03` | `unanswerable` | `FALSE_ANSWER` | Does Helios support GraphQL subscriptions over WebSockets? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:1-4]). |
| `un-04` | `unanswerable` | `FALSE_ANSWER` | How do you enable CUDA GPU scheduling for machine learning tasks in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:73-113]). |
| `un-05` | `unanswerable` | `FALSE_ANSWER` | What is the MSI command-line flag to install Helios as a Windows background service? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:18-24]). |
| `un-06` | `unanswerable` | `FALSE_ANSWER` | How does Helios synchronize conflicting multi-region state using CRDTs? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/architecture.md:13-20]). |
| `un-07` | `unanswerable` | `FALSE_ANSWER` | What causes error HL-7712 in the Apache Kafka connector? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/api_reference.md:31-42]). |
| `un-08` | `unanswerable` | `FALSE_ANSWER` | How do I configure SAML 2.0 single sign-on with Okta in Helios? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/auth_tokens.py:39-71]). |
| `un-09` | `unanswerable` | `FALSE_ANSWER` | What is the monthly price in USD for the Enterprise plan HL-TIER-ENT? | Unanswerable query was answered instead of abstaining (top retrieved: [helios/config.py:38-69]). |
| `un-10` | `unanswerable` | `FALSE_ANSWER` | How do I configure Redis Sentinel failover for Helios session storage? | Unanswerable query was answered instead of abstaining (top retrieved: [docs/adr_004_wal_compaction.md:7-14]). |

## L6: Adaptive CRAG + HyDE (12 failures)

Summary: `GENERATION_MISS`: 1, `RANKING_MISS`: 11

| Query ID | Category | Stage | Query | Detail |
| :--- | :--- | :---: | :--- | :--- |
| `ex-04` | `exact_keyword` | `RANKING_MISS` | What does error HL-3019 indicate during half-open recovery? | Found in top-25 pool but ranked below top-5: helios/circuit_breaker.py:82-92 |
| `ex-08` | `exact_keyword` | `RANKING_MISS` | What is TOKEN_ROTATION_GRACE_S and what error occurs after a key exits the grace window? | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:92-103 |
| `ex-09` | `exact_keyword` | `RANKING_MISS` | Which error code triggers when queue depth hits capacity and what HTTP status maps to it? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:88-95 |
| `ex-10` | `exact_keyword` | `RANKING_MISS` | What is the dead-letter queue name in v3 and which error code logs routing there? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:148-157 |
| `sem-01` | `semantic_conceptual` | `RANKING_MISS` | How does Helios prevent duplicate side effects when a client retries a timed-out job submission? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:79-90 |
| `sem-03` | `semantic_conceptual` | `RANKING_MISS` | How does a lagging worker get stopped from overwriting results after another worker takes over its job? | Found in top-25 pool but ranked below top-5: docs/architecture.md:14-22 |
| `sem-05` | `semantic_conceptual` | `GENERATION_MISS` | How does the observability pipeline avoid dropping rare slow requests while keeping storage costs low? | Answer missed all expected key terms: TailSampler, 250, 5% |
| `sem-10` | `semantic_conceptual` | `RANKING_MISS` | How does Helios partition tenants across nodes without looking up a central routing directory? | Found in top-25 pool but ranked below top-5: helios/storage.py:38-44 |
| `ms-04` | `multi_section` | `RANKING_MISS` | Connect the WAL corruption detection logic in storage.py with the ADR rationale and incident remediation. | Found in top-25 pool but ranked below top-5: docs/adr_004_wal_compaction.md:20-34 |
| `ms-07` | `multi_section` | `RANKING_MISS` | Trace how bearer token expiration and clock skew tolerance are defined in code and documented in the API reference. | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:14-21 |
| `ms-08` | `multi_section` | `RANKING_MISS` | What storage directory, fsync setting, and disk watermark must align between deployment_guide and ADR-004? | Found in top-25 pool but ranked below top-5: docs/deployment_guide.md:7-18 |
| `ms-10` | `multi_section` | `RANKING_MISS` | Explain how rollback from v3 to v2 interacts with HLW3 WAL magic bytes and idempotent replay. | Found in top-25 pool but ranked below top-5: helios/storage.py:14-19 |

## L7: Pareto CRAG (No Reranker) (10 failures)

Summary: `GENERATION_MISS`: 1, `RANKING_MISS`: 9

| Query ID | Category | Stage | Query | Detail |
| :--- | :--- | :---: | :--- | :--- |
| `ex-08` | `exact_keyword` | `RANKING_MISS` | What is TOKEN_ROTATION_GRACE_S and what error occurs after a key exits the grace window? | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:14-22, helios/auth_tokens.py:92-103 |
| `ex-09` | `exact_keyword` | `RANKING_MISS` | Which error code triggers when queue depth hits capacity and what HTTP status maps to it? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:88-95 |
| `ex-10` | `exact_keyword` | `RANKING_MISS` | What is the dead-letter queue name in v3 and which error code logs routing there? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:148-157 |
| `sem-01` | `semantic_conceptual` | `RANKING_MISS` | How does Helios prevent duplicate side effects when a client retries a timed-out job submission? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:79-90 |
| `sem-03` | `semantic_conceptual` | `RANKING_MISS` | How does a lagging worker get stopped from overwriting results after another worker takes over its job? | Found in top-25 pool but ranked below top-5: docs/architecture.md:14-22 |
| `sem-05` | `semantic_conceptual` | `GENERATION_MISS` | How does the observability pipeline avoid dropping rare slow requests while keeping storage costs low? | Answer missed all expected key terms: TailSampler, 250, 5% |
| `sem-10` | `semantic_conceptual` | `RANKING_MISS` | How does Helios partition tenants across nodes without looking up a central routing directory? | Found in top-25 pool but ranked below top-5: helios/storage.py:38-44 |
| `ms-04` | `multi_section` | `RANKING_MISS` | Connect the WAL corruption detection logic in storage.py with the ADR rationale and incident remediation. | Found in top-25 pool but ranked below top-5: docs/adr_004_wal_compaction.md:20-34 |
| `ms-07` | `multi_section` | `RANKING_MISS` | Trace how bearer token expiration and clock skew tolerance are defined in code and documented in the API reference. | Found in top-25 pool but ranked below top-5: docs/api_reference.md:12-16 |
| `ms-08` | `multi_section` | `RANKING_MISS` | What storage directory, fsync setting, and disk watermark must align between deployment_guide and ADR-004? | Found in top-25 pool but ranked below top-5: docs/deployment_guide.md:7-18 |

## L8: Knowledge Graph + CRAG (10 failures)

Summary: `GENERATION_MISS`: 1, `RANKING_MISS`: 8, `RETRIEVAL_MISS`: 1

| Query ID | Category | Stage | Query | Detail |
| :--- | :--- | :---: | :--- | :--- |
| `ex-08` | `exact_keyword` | `RANKING_MISS` | What is TOKEN_ROTATION_GRACE_S and what error occurs after a key exits the grace window? | Found in top-25 pool but ranked below top-5: helios/auth_tokens.py:92-103 |
| `ex-10` | `exact_keyword` | `RANKING_MISS` | What is the dead-letter queue name in v3 and which error code logs routing there? | Found in top-25 pool but ranked below top-5: helios/scheduler.py:148-157 |
| `sem-01` | `semantic_conceptual` | `RETRIEVAL_MISS` | How does Helios prevent duplicate side effects when a client retries a timed-out job submission? | Missed in top-25 candidate pool: helios/scheduler.py:79-90 |
| `sem-03` | `semantic_conceptual` | `RANKING_MISS` | How does a lagging worker get stopped from overwriting results after another worker takes over its job? | Found in top-25 pool but ranked below top-5: docs/architecture.md:14-22 |
| `sem-05` | `semantic_conceptual` | `GENERATION_MISS` | How does the observability pipeline avoid dropping rare slow requests while keeping storage costs low? | Answer missed all expected key terms: TailSampler, 250, 5% |
| `sem-10` | `semantic_conceptual` | `RANKING_MISS` | How does Helios partition tenants across nodes without looking up a central routing directory? | Found in top-25 pool but ranked below top-5: helios/storage.py:38-44 |
| `ms-01` | `multi_section` | `RANKING_MISS` | Compare how heartbeat and lease TTL validation work in config.py versus how the runbook remediates HL-2041. | Found in top-25 pool but ranked below top-5: docs/incident_runbook.md:11-22 |
| `ms-06` | `multi_section` | `RANKING_MISS` | How do payload limits differ by plan tier and where are they enforced for performance and API calls? | Found in top-25 pool but ranked below top-5: docs/performance_tuning.md:7-15 |
| `ms-07` | `multi_section` | `RANKING_MISS` | Trace how bearer token expiration and clock skew tolerance are defined in code and documented in the API reference. | Found in top-25 pool but ranked below top-5: docs/api_reference.md:12-16 |
| `ms-08` | `multi_section` | `RANKING_MISS` | What storage directory, fsync setting, and disk watermark must align between deployment_guide and ADR-004? | Found in top-25 pool but ranked below top-5: docs/deployment_guide.md:7-18 |
