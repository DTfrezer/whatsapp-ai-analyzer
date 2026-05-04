import re
import pandas as pd

def preprocess(data):

    # ✅ Handles BOTH formats:
    # 12/05/23, 2:30 pm - User: msg
    # 12/05/2023, 14:30 - User: msg
    pattern = r'(\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?:\s?[APMapm]{2})?)\s-\s'

    split_data = re.split(pattern, data)

    if len(split_data) < 2:
        return pd.DataFrame()

    dates = split_data[1::2]
    messages = split_data[2::2]

    df = pd.DataFrame({'date': dates, 'user_message': messages})

    # ✅ robust datetime parsing
    df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')

    # ❌ drop invalid rows
    df = df.dropna(subset=['date'])

    users = []
    messages = []

    for message in df['user_message']:
        entry = re.split(r'([^:]+):\s', message, maxsplit=1)
        if len(entry) > 2:
            users.append(entry[1])
            messages.append(entry[2])
        else:
            users.append('group_notification')
            messages.append(entry[0])

    df['user'] = users
    df['message'] = messages
    df.drop(columns=['user_message'], inplace=True)

    # features
    df['only_date'] = df['date'].dt.date
    df['year'] = df['date'].dt.year
    df['month_num'] = df['date'].dt.month
    df['month'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['day_name'] = df['date'].dt.day_name()
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute

    # period
    df['period'] = df['hour'].apply(
        lambda x: f"{x}-00" if x == 23 else f"{x}-{x+1}"
    )

    return df