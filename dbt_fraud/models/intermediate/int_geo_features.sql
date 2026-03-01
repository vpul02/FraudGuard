{{
    config(
        materialized='view',
        schema='intermediate'
    )
}}

/*
  int_geo_features
  ─────────────────
  Grain      : one row per transaction
  Purpose    : Detect geographic anomalies per sender_account.

  Features produced
  ─────────────────
  prev_geo_location         — geo of the previous transaction by same account
  geo_changed               — 1 if geo is different from previous txn
  prev_country_code         — country of previous txn
  country_changed           — 1 if country is different from previous txn
  account_home_geo          — mode geo for this account in the training window
                              (proxy for "home location")
  is_away_from_home         — 1 if current geo ≠ account home geo

  Note on distance:
    The dataset stores geo as text ('US/New York'), not lat/lon co-ordinates.
    True haversine distance is therefore not computable without a geo-lookup
    table. We use a country-change flag as a strong proxy (international
    transactions carry 3–5x higher fraud rate in PaySim-style data).
    A lat/lon lookup can be joined in a later iteration.
*/

with base as (

    select
        transaction_id,
        txn_at,
        sender_account,
        ip_geo_location,
        country_code

    from {{ ref('stg_transactions') }}

),

/*
  Previous geo via LAG — ordered by time within account.
*/
with_prev_geo as (

    select
        transaction_id,
        sender_account,
        ip_geo_location,
        country_code,

        lag(ip_geo_location) over (
            partition by sender_account
            order by txn_at
        )                                               as prev_geo_location,

        lag(country_code) over (
            partition by sender_account
            order by txn_at
        )                                               as prev_country_code

    from base

),

/*
  Account "home" geo: the most-frequent geo per account across the full dataset.
  We use mode() which DuckDB supports.
*/
account_home as (

    select
        sender_account,
        mode(ip_geo_location)   as account_home_geo,
        mode(country_code)      as account_home_country

    from base
    group by sender_account

),

joined as (

    select
        pg.transaction_id,

        pg.prev_geo_location,

        -- Geo-jump: current geo differs from last geo for this account
        case
            when pg.prev_geo_location is null          then null
            when pg.ip_geo_location != pg.prev_geo_location then 1
            else 0
        end                                             as geo_changed,

        pg.prev_country_code,

        -- Country-jump: stronger signal than city-level change
        case
            when pg.prev_country_code is null          then null
            when pg.country_code != pg.prev_country_code then 1
            else 0
        end                                             as country_changed,

        ah.account_home_geo,
        ah.account_home_country,

        -- Away-from-home: current geo ≠ account's modal geo
        case
            when pg.ip_geo_location != ah.account_home_geo then 1
            else 0
        end                                             as is_away_from_home,

        -- Away-from-home country
        case
            when pg.country_code != ah.account_home_country then 1
            else 0
        end                                             as is_away_from_home_country

    from with_prev_geo pg
    left join account_home ah using (sender_account)

)

select * from joined
