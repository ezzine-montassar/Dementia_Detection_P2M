import pandas as pd

df = pd.read_csv('youtube_dementia_database.csv')
filtered_df = df[df['glasses'] == 'no']
filtered_df.to_csv('YTDemtalk_filtred.csv', index=False)