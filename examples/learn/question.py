import omxcore

with open("rides.csv", "w") as f:
    f.write("""paid_by,miles,total
card,1.2,14.40
cash,0.4,8.00
card,3.0,24.50
card,0.2,6.10
cash,2.5,19.00
""")

r = omxcore.sql("""
    SELECT paid_by, SUM(total) AS money
    FROM 'rides.csv'
    WHERE miles >= 1
    GROUP BY paid_by
    ORDER BY money DESC
""")
for paid_by, money in r.fetchall():
    print(paid_by, money)
