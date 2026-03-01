{{
    config(
        materialized='table',
        schema='marts'
    )
}}

/*
  fct_transaction_features
  ─────────────────────────
  Grain      : one row per transaction (transaction_id is PK)
  Purpose    : The final ML-ready feature table. Joins every intermediate
               feature model onto the cleaned staging base to produce a
               single wide row per transaction that can be directly loaded
               into model training (XGBoost / scikit-learn).

  Feature groups
  ──────────────
  Identity       : transaction_id, txn_at, txn_date
  Amount         : amount, log_amount, is_round_amount
  Velocity       : txn_count_1h/24h/7d, txn_amount_1h/24h/7d
  Timing         : time_since_prev_txn_seconds, is_first_txn_for_account
  Geo            : geo_changed, country_changed, is_away_from_home, is_away_from_home_country
  Device         : is_new_device_for_account, account_device_txn_count,
                   account_distinct_devices, account_device_diversity
  MCC risk       : is_high_risk_mcc, mcc_risk_score, mcc_historical_fraud_rate,
                   mcc_risk_label, mcc_is_known
  Account        : sender_account, receiver_account, country_code
  Label          : is_fraud  (ground truth — excluded from inference features)
*/

with base as (

    select
        -- Identity
        transaction_id,
        txn_at,
        txn_date,
        txn_hour,

        -- Amount features
        amount,
        log_amount,
        is_round_amount,

        -- Raw categorical (for reference / filtering)
        sender_account,
        receiver_account,
        merchant_category,
        device_id,
        ip_geo_location,
        country_code,
        is_high_risk_mcc,

        -- Label
        is_fraud

    from {{ ref('stg_transactions') }}

),

velocity as (

    select
        transaction_id,
        txn_count_1h,
        txn_amount_1h,
        txn_count_24h,
        txn_amount_24h,
        txn_count_7d,
        txn_amount_7d,
        time_since_prev_txn_seconds,
        is_first_txn_for_account

    from {{ ref('int_account_velocity') }}

),

geo as (

    select
        transaction_id,
        prev_geo_location,
        geo_changed,
        prev_country_code,
        country_changed,
        account_home_geo,
        is_away_from_home,
        is_away_from_home_country

    from {{ ref('int_geo_features') }}

),

device as (

    select
        transaction_id,
        is_new_device_for_account,
        account_device_txn_count,
        account_distinct_devices,
        account_device_diversity

    from {{ ref('int_device_features') }}

),

mcc as (

    select
        transaction_id,
        mcc_risk_label,
        mcc_historical_fraud_rate,
        mcc_risk_score,
        mcc_is_known

    from {{ ref('int_mcc_risk') }}

),

/*
  Composite risk score: a transparent weighted sum of individual risk signals
  used for quick ranking before ML scoring. NOT a substitute for the model.

  Weights chosen to roughly match PaySim feature importances:
    velocity burst (24h count)       → 0.25
    geo anomaly                      → 0.20
    MCC risk                         → 0.20
    new device                       → 0.15
    round-amount pattern             → 0.10
    country change                   → 0.10
*/
final as (

    select
        -- ── Identity ───────────────────────────────────────────────────────
        b.transaction_id,
        b.txn_at,
        b.txn_date,
        b.txn_hour,

        -- ── Raw fields (for analysis; excluded from ML features list) ──────
        b.sender_account,
        b.receiver_account,
        b.merchant_category,
        b.device_id,
        b.ip_geo_location,
        b.country_code,

        -- ── Amount features ────────────────────────────────────────────────
        b.amount,
        b.log_amount,
        b.is_round_amount,

        -- ── Velocity features ──────────────────────────────────────────────
        v.txn_count_1h,
        v.txn_amount_1h,
        v.txn_count_24h,
        v.txn_amount_24h,
        v.txn_count_7d,
        v.txn_amount_7d,

        -- ── Timing features ────────────────────────────────────────────────
        v.time_since_prev_txn_seconds,
        v.is_first_txn_for_account,

        -- ── Geo features ───────────────────────────────────────────────────
        g.prev_geo_location,
        g.account_home_geo,
        coalesce(g.geo_changed, 0)              as geo_changed,
        coalesce(g.country_changed, 0)          as country_changed,
        g.is_away_from_home,
        g.is_away_from_home_country,

        -- ── Device features ────────────────────────────────────────────────
        d.is_new_device_for_account,
        d.account_device_txn_count,
        d.account_distinct_devices,
        d.account_device_diversity,

        -- ── MCC risk features ──────────────────────────────────────────────
        b.is_high_risk_mcc,
        m.mcc_risk_label,
        m.mcc_historical_fraud_rate,
        m.mcc_risk_score,
        m.mcc_is_known,

        -- ── Composite heuristic risk score (0–1 approx) ───────────────────
        round(
            least(1.0,
                  (least(v.txn_count_24h, 20) / 20.0) * 0.25
                + coalesce(g.is_away_from_home, 0)       * 0.20
                + m.mcc_risk_score                        * 0.20
                + d.is_new_device_for_account             * 0.15
                + b.is_round_amount                       * 0.10
                + coalesce(g.country_changed, 0)         * 0.10
            ), 4
        )                                               as heuristic_risk_score,

        -- ── Ground-truth label ─────────────────────────────────────────────
        b.is_fraud

    from base b
    left join velocity v using (transaction_id)
    left join geo      g using (transaction_id)
    left join device   d using (transaction_id)
    left join mcc      m using (transaction_id)

)

select * from final
