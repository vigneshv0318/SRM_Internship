import psycopg2
import random
import time
from datetime import datetime

conn = psycopg2.connect(
    database="tempsensor",
    user="postgres",
    password="root123",
    host="localhost",
    port="5432"
)

cursor = conn.cursor()

while True:
    temp = round(random.uniform(38, 91), 2)
    pressure = round(random.uniform(-55, -54), 4)

    cursor.execute(
        """
        INSERT INTO temperature_readings
        (timestamp,temp,pressure)
        VALUES (%s,%s,%s)
        """,
        (datetime.now(), temp, pressure)
    )

    conn.commit()

    print(f"{datetime.now()}  Temp={temp}")

    time.sleep(10)