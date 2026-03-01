{{
    config(
        materialized='view',
        schema='intermediate'
    )
}}

/*
  int_mcc_risk
  ─────────────
  Grain      : one row per transaction
  Purpose    : Join the precomputed MCC risk score seed onto each transaction.
               Provides historical_fraud_rate and risk_score (0–1) for the
               merchant category. Unknown MCCs get a default mid-risk score.

  Features produced
  ─────────────────
  mcc_risk_label          — human-readable risk label for the MCC
  mcc_historical_fraud_rate — historical fraud rate for this MCC category
  mcc_risk_score          — normalised risk score 0–1 (from seed)
  mcc_is_known            — 1 if the MCC is in the seed table
*/

with txn as (

    select
        transaction_id,
        merchant_category,
        is_high_risk_mcc

    from {{ ref('stg_transactions') }}

),

risk_lookup as (

    select
        merchant_category,
        risk_label,
        historical_fraud_rate,
        risk_score

    from {{ ref('mcc_risk_scores') }}

),

joined as (

    select
        t.transaction_id,

        coalesce(r.risk_label, 'unknown')                   as mcc_risk_label,
        coalesce(r.historical_fraud_rate, 0.005)            as mcc_historical_fraud_rate,

        -- Unknown MCC gets a cautious mid-low score (0.30)
        coalesce(r.risk_score, 0.30)                        as mcc_risk_score,

        case when r.merchant_category is not null then 1 else 0
        end                                                  as mcc_is_known

    from txn t
    left join risk_lookup r
           on t.merchant_category = r.merchant_category

)

select * from joined
