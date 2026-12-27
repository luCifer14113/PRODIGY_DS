import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

pop = pd.read_csv(
    r'D:\LUBDUB\PRODIGY_DS\API_SP.POP.TOTL_DS2_en_csv_v2_38144.csv',
    skiprows=4,
)

countries_to_plot = ['United States', 'Canada', 'Brazil', 'Japan', 'Germany', 'France']
filtered_data = pop[pop['Country Name'].isin(countries_to_plot)].copy()

filtered_data['2020_millions'] = pd.to_numeric(filtered_data['2020'], errors='coerce') / 1e6
filtered_data = filtered_data.sort_values('2020_millions', ascending=False)

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=filtered_data, x='Country Name', y='2020_millions', ax=ax)

ax.set_ylabel('Population in 2020 (Millions)')
ax.set_title('2020 Population by Country')
ax.tick_params(axis='x', rotation=35)
ax.set_ylim(0, filtered_data['2020_millions'].max() * 1.15)  # headroom so bars aren't clipped

for container in ax.containers:
    ax.bar_label(container, fmt='%.1fM', padding=3)

plt.tight_layout()
plt.show()

pop_2020 = pd.to_numeric(pop['2020'], errors='coerce').dropna()
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(data=pop_2020, bins=25, kde=True, log_scale=True, ax=ax)

ax.set_xlabel('2020 Population (log scale)')
ax.set_ylabel('Number of Entries')
ax.set_title('Distribution of 2020 Population')
plt.tight_layout()
plt.show()