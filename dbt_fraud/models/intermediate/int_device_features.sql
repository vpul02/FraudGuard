{{
    config(
        materialized='view',
        schema='intermediate'
    )
}}

/*
  int_device_features
  ────────────────────
  Grain      : one row per transaction
  Purpose    : Detect device-account anomalies.
               A device seen for the first time on a given account is a
               strong fraud signal — legitimate users rarely switch devices
               mid-session.

  Features produced
  ─────────────────
  account_device_txn_count  — number of prior transactions from this
                              (sender_account, device_id) pair
  is_new_device_for_account — 1 if this is the first time the device appears
                              for this account
  account_distinct_devices  — count of distinct devices ever seen for account
  account_device_diversity  — distinct_devices / total_txns (normalised)
*/

with base as (

    select
        transaction_id,
        txn_at,
        sender_account,
        device_id

    from {{ ref('stg_transactions') }}

),

/*
  For each (account, device) pair: count prior transactions using a
  self-referencing window ordered by time.

  DuckDB window ROWS BETWEEN allows ROW-level counting (not range).
  We use ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING so the current
  row itself is excluded — this gives "how many times has this device been
  seen for this account BEFORE now".
*/
device_history as (

    select
        transaction_id,
        sender_account,
        device_id,

        count(*) over (
            partition by sender_account, device_id
            order by txn_at
            rows between unbounded preceding and 1 preceding
        )                                                   as account_device_txn_count,

        -- Count of distinct devices used by this account up to (but not
        -- including) the current transaction.
        count(distinct device_id) over (
            partition by sender_account
            order by txn_at
            rows between unbounded preceding and 1 preceding
        )                                                   as account_distinct_devices_so_far,

        -- Total transactions by account up to (not including) current
        count(*) over (
            partition by sender_account
            order by txn_at
            rows between unbounded preceding and 1 preceding
        )                                                   as account_txn_count_so_far

    from base

),

enriched as (

    select
        transaction_id,

        coalesce(account_device_txn_count, 0)               as account_device_txn_count,

        -- New device: no prior transactions on this (account, device) pair
        case
            when coalesce(account_device_txn_count, 0) = 0 then 1
            else 0
        end                                                  as is_new_device_for_account,

        coalesce(account_distinct_devices_so_far, 0)         as account_distinct_devices,

        -- Device diversity ratio; 0 for first transaction (no history)
        case
            when coalesce(account_txn_count_so_far, 0) = 0 then 0.0
            else
                round(
                    cast(coalesce(account_distinct_devices_so_far, 0) as double)
                    / cast(account_txn_count_so_far as double),
                    4
                )
        end                                                  as account_device_diversity

    from device_history

)

select * from enriched
