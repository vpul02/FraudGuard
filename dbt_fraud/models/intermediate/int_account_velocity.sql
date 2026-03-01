{{
    config(
        materialized='view',
        schema='intermediate'
    )
}}

/*
  int_account_velocity
  ─────────────────────
  Grain      : one row per transaction
  Purpose    : Rolling velocity features per sender_account over
               1h / 24h / 7d windows, computed via DuckDB window functions.
               These are the most predictive features in fraud models —
               a sudden spike in transaction count or amount is a strong signal.

  Features produced
  ─────────────────
  txn_count_1h   / txn_amount_1h    — rolling 1-hour window
  txn_count_24h  / txn_amount_24h   — rolling 24-hour window
  txn_count_7d   / txn_amount_7d    — rolling 7-day window
  time_since_prev_txn_seconds       — seconds since the previous transaction
                                      by the same account (NULL if first txn)
*/

with base as (

    select
        transaction_id,
        txn_at,
        sender_account,
        amount

    from {{ ref('stg_transactions') }}

),

/*
  DuckDB supports RANGE BETWEEN INTERVAL ... PRECEDING on TIMESTAMP columns.
  We compute each window as a separate CTE for readability.
*/

velocity_1h as (

    select
        transaction_id,
        -- Count of transactions in 1-hour window BEFORE (exclusive) current row
        count(*) over (
            partition by sender_account
            order by txn_at
            range between interval 1 hour preceding and interval 0 seconds preceding
        )                                                        as txn_count_1h,

        sum(amount) over (
            partition by sender_account
            order by txn_at
            range between interval 1 hour preceding and interval 0 seconds preceding
        )                                                        as txn_amount_1h

    from base

),

velocity_24h as (

    select
        transaction_id,
        count(*) over (
            partition by sender_account
            order by txn_at
            range between interval 24 hours preceding and interval 0 seconds preceding
        )                                                        as txn_count_24h,

        sum(amount) over (
            partition by sender_account
            order by txn_at
            range between interval 24 hours preceding and interval 0 seconds preceding
        )                                                        as txn_amount_24h

    from base

),

velocity_7d as (

    select
        transaction_id,
        count(*) over (
            partition by sender_account
            order by txn_at
            range between interval 7 days preceding and interval 0 seconds preceding
        )                                                        as txn_count_7d,

        sum(amount) over (
            partition by sender_account
            order by txn_at
            range between interval 7 days preceding and interval 0 seconds preceding
        )                                                        as txn_amount_7d

    from base

),

/*
  Time-since-last-transaction: lag within account partition.
  A very short gap (seconds) is a velocity-burst signal; very long gap
  (days) means the account is returning after dormancy — both are fraud signals
  but in different directions.
*/
time_since_prev as (

    select
        transaction_id,
        txn_at,
        sender_account,

        lag(txn_at) over (
            partition by sender_account
            order by txn_at
        )                                                        as prev_txn_at

    from base

),

joined as (

    select
        b.transaction_id,

        -- 1h velocity
        coalesce(v1.txn_count_1h,  0)                           as txn_count_1h,
        coalesce(v1.txn_amount_1h, 0.0)                         as txn_amount_1h,

        -- 24h velocity
        coalesce(v24.txn_count_24h,  0)                         as txn_count_24h,
        coalesce(v24.txn_amount_24h, 0.0)                       as txn_amount_24h,

        -- 7d velocity
        coalesce(v7.txn_count_7d,  0)                           as txn_count_7d,
        coalesce(v7.txn_amount_7d, 0.0)                         as txn_amount_7d,

        -- Time since previous transaction (seconds; NULL for first txn)
        case
            when tsp.prev_txn_at is null then null
            else epoch(b.txn_at) - epoch(tsp.prev_txn_at)
        end                                                      as time_since_prev_txn_seconds,

        -- Flag: is this the account's first-ever transaction in dataset?
        case when tsp.prev_txn_at is null then 1 else 0 end      as is_first_txn_for_account

    from base b
    left join velocity_1h  v1  using (transaction_id)
    left join velocity_24h v24 using (transaction_id)
    left join velocity_7d  v7  using (transaction_id)
    left join time_since_prev tsp using (transaction_id)

)

select * from joined
