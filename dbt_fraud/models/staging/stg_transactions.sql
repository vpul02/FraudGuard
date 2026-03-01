{{
    config(
        materialized='view',
        schema='staging'
    )
}}

/*
  stg_transactions
  ────────────────
  Grain      : one row per raw transaction (same as raw.raw_transactions)
  Purpose    : Clean types, standardise nulls, add derived columns used
               downstream. This is the single source of truth for all
               intermediate and mart models.
  Source     : {{ source('raw', 'raw_transactions') }}
*/

with source as (

    select * from {{ source('raw', 'raw_transactions') }}

),

cleaned as (

    select
        -- ── Identity ───────────────────────────────────────────────────────
        transaction_id,

        -- ── Timestamps ─────────────────────────────────────────────────────
        -- Ensure UTC; raw column is already TIMESTAMP but may lack tz info
        cast(timestamp as timestamp) as txn_at,

        -- Convenient date parts for partitioning / filtering
        cast(timestamp as date)                              as txn_date,
        date_trunc('hour', cast(timestamp as timestamp))    as txn_hour,

        -- ── Amounts ────────────────────────────────────────────────────────
        round(cast(amount as double), 2)                    as amount,
        ln(greatest(cast(amount as double), 1.0))           as log_amount,

        -- Round-amount flag (structuring signal)
        case
            when cast(amount as double) >= 1000
             and cast(amount as double) % 100 = 0  then 1
            else 0
        end                                                  as is_round_amount,

        -- ── Accounts ───────────────────────────────────────────────────────
        trim(upper(sender_account))                          as sender_account,
        trim(upper(receiver_account))                        as receiver_account,

        -- ── Merchant ───────────────────────────────────────────────────────
        trim(merchant_category)                              as merchant_category,

        -- High-risk MCC flag (gambling, quasi-cash, crypto)
        case
            when trim(merchant_category) in ('7995', '6012', '6051', '6211') then 1
            else 0
        end                                                  as is_high_risk_mcc,

        -- ── Device / geo ───────────────────────────────────────────────────
        trim(device_id)                                      as device_id,
        trim(ip_geo_location)                                as ip_geo_location,

        -- Extract country prefix (e.g. 'US' from 'US/New York')
        split_part(trim(ip_geo_location), '/', 1)           as country_code,

        -- ── Label ──────────────────────────────────────────────────────────
        cast(is_fraud as integer)                            as is_fraud

    from source
    where transaction_id is not null
      and amount        is not null
      and amount        > 0

)

select * from cleaned
