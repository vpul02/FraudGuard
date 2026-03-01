import duckdb
conn = duckdb.connect('data/fraud.duckdb', read_only=True)
print('=== fct_transaction_features SCHEMA ===')
desc = conn.execute('DESCRIBE marts.fct_transaction_features').fetchdf()
print(desc[['column_name','column_type']].to_string(index=False))
print()
print('=== Row count / fraud rate ===')
r = conn.execute("""
    SELECT COUNT(*) total, SUM(is_fraud) fraud,
           ROUND(100.0*SUM(is_fraud)/COUNT(*),3) pct
    FROM marts.fct_transaction_features
""").fetchone()
print(f'  rows={r[0]:,}  fraud={r[1]:,}  rate={r[2]}%')
print()
print('=== Date range ===')
dr = conn.execute("""
    SELECT MIN(txn_at) mn, MAX(txn_at) mx FROM marts.fct_transaction_features
""").fetchone()
print(f'  min={dr[0]}  max={dr[1]}')
print()
print('=== Sample row (non-null check) ===')
samp = conn.execute('SELECT * FROM marts.fct_transaction_features LIMIT 1').fetchdf()
for col in samp.columns:
    print(f'  {col}: {samp[col].iloc[0]}')
conn.close()
