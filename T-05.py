import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


DATA_PATH = r"D:\LUBDUB\PRODIGY_DS\US_Accidents_March23.csv"  



SAMPLE_FRAC = 0.1  # 10% sample


df = pd.read_csv(
    DATA_PATH,
    skiprows=lambda i: i > 0 and random.random() > SAMPLE_FRAC,
    low_memory=False
)

print(f"Loaded sample shape: {df.shape}")
print("Columns:", df.columns.tolist())


df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')

# Drop rows missing essential fields
df.dropna(subset=['Start_Time', 'Start_Lat', 'Start_Lng', 'Severity'], inplace=True)

weather_num_cols = ['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Wind_Speed(mph)', 'Precipitation(in)']
for col in weather_num_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

if 'Weather_Condition' in df.columns:
    df['Weather_Condition'] = df['Weather_Condition'].fillna('Unknown')

df['Hour'] = df['Start_Time'].dt.hour
df['DayOfWeek'] = df['Start_Time'].dt.day_name()
df['Month'] = df['Start_Time'].dt.month

def time_of_day(hour):
    if 5 <= hour < 12: return 'Morning'
    elif 12 <= hour < 17: return 'Afternoon'
    elif 17 <= hour < 21: return 'Evening'
    else: return 'Night'

df['Time_of_Day'] = df['Hour'].apply(time_of_day)


plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
df['Hour'].value_counts().sort_index().plot(kind='bar', color='#4C72B0')
plt.title('Accidents by Hour of Day')
plt.xlabel('Hour')
plt.ylabel('Number of Accidents')


plt.subplot(1, 2, 2)
day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
df['DayOfWeek'].value_counts().reindex(day_order).plot(kind='bar', color='#DD8452')
plt.title('Accidents by Day of Week')
plt.xlabel('Day')
plt.ylabel('Number of Accidents')

plt.tight_layout()
plt.show()


top_weather = df['Weather_Condition'].value_counts().head(15).index
plt.figure(figsize=(12, 6))
sns.countplot(data=df[df['Weather_Condition'].isin(top_weather)],
              y='Weather_Condition', order=top_weather, palette='viridis')
plt.title('Top 15 Weather Conditions During Accidents')
plt.xlabel('Number of Accidents')
plt.ylabel('Weather Condition')
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, ['Visibility(mi)', 'Temperature(F)', 'Humidity(%)']):
    if col in df.columns:
        sns.boxplot(data=df, x='Severity', y=col, ax=ax, palette='coolwarm')
        ax.set_title(f'{col} vs Severity')
plt.tight_layout()
plt.show()

road_flags = ['Crossing', 'Junction', 'Traffic_Signal', 'Station', 'Stop', 'Bump']
existing_flags = [c for c in road_flags if c in df.columns]

if existing_flags:
    
    presence_rates = df[existing_flags].mean() * 100
    plt.figure(figsize=(10, 5))
    presence_rates.sort_values().plot(kind='barh', color='teal')
    plt.title('Presence Rate of Road Features in Accidents')
    plt.xlabel('Percentage of Accidents (%)')
    plt.tight_layout()
    plt.show()

    avg_sev = {flag: df[df[flag] == True]['Severity'].mean() for flag in existing_flags}
    plt.figure(figsize=(10, 5))
    pd.Series(avg_sev).sort_values().plot(kind='barh', color='coral')
    plt.title('Average Accident Severity by Road Feature Presence')
    plt.xlabel('Average Severity')
    plt.tight_layout()
    plt.show()


plot_df = df.sample(n=min(20000, len(df)), random_state=42) if len(df) > 20000 else df

plt.figure(figsize=(14, 8))
sc = plt.scatter(plot_df['Start_Lng'], plot_df['Start_Lat'],
                 c=plot_df['Severity'], cmap='Reds', alpha=0.4, s=5)
plt.colorbar(sc, label='Severity')
plt.title('Accident Hotspots (Colored by Severity)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.tight_layout()
plt.show()


if 'State' in df.columns:
    top_states = df['State'].value_counts().head(10)
    plt.figure(figsize=(10, 5))
    top_states.plot(kind='bar', color='steelblue')
    plt.title('Top 10 States by Accident Count')
    plt.xlabel('State')
    plt.ylabel('Number of Accidents')
    plt.tight_layout()
    plt.show()


pivot = pd.crosstab(df['Time_of_Day'], df['Weather_Condition'])

top_weather_10 = df['Weather_Condition'].value_counts().head(10).index
pivot = pivot[top_weather_10]

plt.figure(figsize=(14, 6))
sns.heatmap(pivot, annot=True, fmt='d', cmap='YlOrRd')
plt.title('Heatmap: Time of Day vs Weather Condition (Accident Counts)')
plt.xlabel('Weather Condition')
plt.ylabel('Time of Day')
plt.tight_layout()
plt.show()


print("\n--- KEY PATTERNS ---")
print(f"Peak accident hour: {df['Hour'].mode()[0]}:00")
print(f"Most common weather: {df['Weather_Condition'].mode()[0]}")
print(f"Most common time of day: {df['Time_of_Day'].mode()[0]}")
if 'State' in df.columns:
    print(f"State with most accidents: {df['State'].mode()[0]}")