CREATE OR REPLACE VIEW vw_credit_features AS
SELECT
    client_id,
    limit_bal,
    sex,
    -- Fix undocumented education codes (0, 5, 6 -> 4 'Others')
    CASE WHEN education IN (0, 5, 6) THEN 4 ELSE education END AS education_clean,
    -- Fix undocumented marriage code (0 -> 3 'Others')
    CASE WHEN marriage = 0 THEN 3 ELSE marriage END AS marriage_clean,
    age,
    pay_0, pay_2, pay_3, pay_4, pay_5, pay_6,
    bill_amt1, bill_amt2, bill_amt3, bill_amt4, bill_amt5, bill_amt6,
    pay_amt1, pay_amt2, pay_amt3, pay_amt4, pay_amt5, pay_amt6,
    
    -- 1. Credit Utilization Ratio (September)
    ROUND(bill_amt1 / NULLIF(limit_bal, 0), 4) AS util_ratio_sept,
    
    -- 2. Payment-to-Bill Ratio (September; defaults to 1.0 if bill was <= 0)
    CASE 
        WHEN bill_amt1 <= 0 THEN 1.0
        ELSE ROUND(pay_amt1 / bill_amt1, 4)
    END AS pay_to_bill_sept,
    
    -- 3. Count of months with delayed payment (pay_X > 0)
    (CASE WHEN pay_0 > 0 THEN 1 ELSE 0 END +
     CASE WHEN pay_2 > 0 THEN 1 ELSE 0 END +
     CASE WHEN pay_3 > 0 THEN 1 ELSE 0 END +
     CASE WHEN pay_4 > 0 THEN 1 ELSE 0 END +
     CASE WHEN pay_5 > 0 THEN 1 ELSE 0 END +
     CASE WHEN pay_6 > 0 THEN 1 ELSE 0 END) AS months_delayed_count,
     
    -- 4. 6-Month Bill Trend (Recent bill minus oldest bill)
    (bill_amt1 - bill_amt6) AS bill_trend,
    
    default_next_month
FROM credit_applications;

