CREATE EXTERNAL TABLE IF NOT EXISTS btcr.sample (
  id string, month string, `default` tinyint, loan_amnt double, log_annual_inc double, verification_status string,
  dti double, emp_length string, home_ownership string, purpose string, addr_state string, fico double,
  credit_history_months double, open_acc double, total_acc double, revol_bal double, revol_util double,
  inq_last_6mths double, delinq_2yrs double, pub_rec double, mths_since_last_delinq double, sub_grade string,
  job_title string, description string, added_on_stamps smallint, has_description tinyint, log_words double,
  split_main string, split_desc string)
PARTITIONED BY (year int)
STORED AS PARQUET
LOCATION 's3://{bucket}/sample/'
