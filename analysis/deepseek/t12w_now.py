import datetime
print('utc', datetime.datetime.utcnow().isoformat(timespec='seconds'))
print('local', datetime.datetime.now().isoformat(timespec='seconds'))
