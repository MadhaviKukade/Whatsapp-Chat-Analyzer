import re
import pandas as pd
import nltk
nltk.download('vader_lexicon')



def preprocessor(data):
    # Regular expression to capture date-time pattern
    pattern = r'\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}\s*[APap][Mm]\s-\s'

    # Split and extract messages and dates
    messages = re.split(pattern, data)
    dates = re.findall(pattern, data)

    # Clean up empty entries
    messages = [m.strip() for m in messages if m.strip()]
    dates = [d.strip(" -") for d in dates if d.strip()]

    # Ensure equal length before creating DataFrame
    min_len = min(len(messages), len(dates))
    messages = messages[:min_len]
    dates = dates[:min_len]

    # Create initial DataFrame
    df = pd.DataFrame({
        'user_message': messages,
        'message_date': dates
    })

    # Convert message_date to datetime
    df['message_date'] = pd.to_datetime(df['message_date'], format='mixed', dayfirst=True, errors='coerce')
    df.rename(columns={'message_date': 'date'}, inplace=True)

    # Separate users and messages
    users = []
    msgs = []

    for message in df['user_message']:
        # Split username and message using regex
        entry = re.split(r'([\w\W]+?):\s', message)
        if len(entry) > 2:
            users.append(entry[1])
            msgs.append(entry[2])
        else:
            users.append('group_notification')
            msgs.append(entry[0])

    # Add new columns to dataframe
    df['user'] = users
    df['message'] = msgs
    df.drop(columns=['user_message'], inplace=True)

    # Extract datetime components
    df['only_date'] = df['date'].dt.date
    df['year'] = df['date'].dt.year
    df['month_num'] = df['date'].dt.month
    df['month'] = df['date'].dt.month_name()
    df['day'] = df['date'].dt.day
    df['day_name'] = df['date'].dt.day_name()
    df['hour'] = df['date'].dt.hour
    df['minute'] = df['date'].dt.minute

    period = []
    for hour in df[['day_name', 'hour']]['hour']:
        if hour == 23:
            period.append(str(hour) + "-" + str('00'))
        elif hour == 0:
            period.append(str('00') + "-" + str(hour + 1))
        else:
            period.append(str(hour) + "-" + str(hour + 1))

    df['period'] = period

    return df
