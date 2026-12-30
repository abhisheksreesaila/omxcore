import omxcore

# ten coins of 10 cents, as floats
total = 0.0
for coin in [0.10] * 10:
    total += coin
print(total)

# the same coins, as exact decimals
with open("coins.csv", "w") as f:
    f.write("coin\n" + "0.10\n" * 10)
r = omxcore.sql("""
    SELECT SUM(coin) AS total
    FROM 'coins.csv'
""")
print(r.fetchall()[0][0])
