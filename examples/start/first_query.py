import omxcore

open("orders.csv", "w").write("""region,qty,revenue
West,3,12.50
East,1,4.00
West,5,20.25
North,4,9.99
East,7,30.00
""")

r = omxcore.sql("""
    SELECT region, SUM(revenue) AS revenue
    FROM 'orders.csv'
    GROUP BY region ORDER BY revenue DESC
""")

print(r.fetchall())          # or r.to_polars(), r.to_pandas(), r.to_arrow()
print(r.device)              # the chip it ran on
print(r.notes.splitlines()[-1])   # and why
