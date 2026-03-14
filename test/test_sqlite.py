import sqlite3
conn = sqlite3.connect('E:/fitmind_project/fitmind.db')
cursor = conn.cursor()

for table in ['users', 'workout_sessions']:
    print(f'\n=== 表：{table} ===')
    cursor.execute(f'PRAGMA table_info({table})')
    for col in cursor.fetchall():
        print(f'  字段名:{col[1]}  类型:{col[2]}')
    cursor.execute(f'SELECT COUNT(*) FROM {table}')
    print(f'  记录数: {cursor.fetchone()[0]}')
    cursor.execute(f'SELECT * FROM {table} LIMIT 1')
    row = cursor.fetchone()
    if row:
        cols = [d[0] for d in cursor.description]
        print(f'  示例: {dict(zip(cols, row))}')

conn.close()