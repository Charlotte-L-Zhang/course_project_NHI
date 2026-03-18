import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Phase 1: Data Import and Structure
file_meteo = '/Users/zhangleyi/Desktop/pythonsmear/smeardata_meteo.txt'
file_light = '/Users/zhangleyi/Desktop/pythonsmear/smeardata_light.csv'
file_flux  = '/Users/zhangleyi/Desktop/pythonsmear/smeardata_flux.csv'
print("Step 1: Reading files...")

# 1. Reading Meteo
print("  -> READING Meteo...")
cols_meteo = ['Year', 'Month', 'Day', 'Hour', 'Minute', 'HYY_META.T168']
df_meteo = pd.read_csv(file_meteo, usecols=cols_meteo, sep=r'\s+')

# 2. Reading Light
print("  -> READING Light...")
cols_light = ['Year', 'Month', 'Day', 'Hour', 'Minute', 'HYY_META.PAR']
df_light = pd.read_csv(file_light, usecols=cols_light, sep=',')

# 3. Reading Flux (GPP)
print("  -> READING Flux...")
cols_flux = ['Year', 'Month', 'Day', 'Hour', 'Minute', 'HYY_EDDY233.GPP']
df_flux = pd.read_csv(file_flux, usecols=cols_flux, sep=',')


# Phase 2: Pre-processing and Cleaning
print("Step 2: Merging data...")

df_temp = pd.merge(df_meteo, df_light, on=['Year', 'Month', 'Day', 'Hour', 'Minute'])
df_final = pd.merge(df_temp, df_flux, on=['Year', 'Month', 'Day', 'Hour', 'Minute'])

print("Cleaning data...")

# 组合时间列
df_final['Timestamp'] = pd.to_datetime(df_final[['Year', 'Month', 'Day', 'Hour', 'Minute']])
df_final.set_index('Timestamp', inplace=True)
# clean empty values
df_clean = df_final.dropna().copy()
df_clean['GPP_uptake'] = df_clean['HYY_EDDY233.GPP'] * -1
print(f"  -> Cleaning finished, valid rows: {len(df_clean)}")


# Phase 3: Data Aggregation (Resampling)
# Daily Mean
df_daily = df_clean.resample('D').mean()


# Phase 4: Seasonal Filtering
# filtering months May to September
df_season = df_daily[df_daily.index.month.isin([5, 6, 7, 8, 9])]

# Smoothing the lines
df_season = df_season.rolling(window=7, center=True).mean()

# 我们不再用“日期”做X轴，而是用 0, 1, 2, 3... 这种“行号”做X轴
# 这样 2015-09-30 (第150行) 后面紧接着就是 2016-05-01 (第151行)
# 中间就没有缝隙了！
df_plot = df_season.reset_index()

# Phase 5: Visualization

print("-> Graphing...")

fig, ax1 = plt.subplots(figsize=(50, 10))
# Left: GPP
df_final['GPP_uptake'] = df_final['HYY_EDDY233.GPP']* -1
color_gpp = '#B0C4DE'
ax1.plot(df_plot.index, df_plot['GPP_uptake'], color=color_gpp, linewidth=1.5, label='GPP')
ax1.set_ylabel('GPP Uptake', color=color_gpp, fontsize=12, fontweight='bold')
ax1.tick_params(axis='y', labelcolor=color_gpp)
ax1.grid(True, axis='y', linestyle='--', alpha=0.3)
ax1.grid(False, axis='x')

# Right axis 1: Temperature
ax2 = ax1.twinx()
color_temp = '#1E90FF'
ax2.plot(df_plot.index, df_plot['HYY_META.T168'], color=color_temp, linewidth=1.5, alpha=0.8, label='Temp')
ax2.set_ylabel('Temperature (°C)', color=color_temp, fontsize=12, fontweight='bold')
ax2.tick_params(axis='y', labelcolor=color_temp)

# Right axis 2: PAR
ax3 = ax1.twinx()
color_par = '#20B2AA'
ax3.spines["right"].set_position(("axes", 1.08))
ax3.plot(df_plot.index, df_plot['HYY_META.PAR'], color=color_par, linewidth=1.5, alpha=0.6, label='PAR')
ax3.set_ylabel('PAR', color=color_par, fontsize=12, fontweight='bold')
ax3.tick_params(axis='y', labelcolor=color_par)
ax3.spines["right"].set_visible(True)


# 找出每一年开始的位置 (行号)
# 逻辑：当年份发生变化时，记录那个位置
years = df_plot['Timestamp'].dt.year.unique()
year_positions = []
year_labels = []

# 循环每一年，找到这一年数据的“中间位置”写年份，并在“结束位置”画虚线
for year in years:
    # 找到这一年的所有数据
    data_this_year = df_plot[df_plot['Timestamp'].dt.year == year]

    if len(data_this_year) > 0:
        mid_idx = data_this_year.index[len(data_this_year) // 2]
        year_positions.append(mid_idx)
        year_labels.append(str(year))

        # 计算结束位置 (用来画竖直虚线，分割年份)
        end_idx = data_this_year.index[-1]
        # 画一条灰色的竖线，表示这一年结束了
        ax1.axvline(x=end_idx, color='gray', linestyle='--', linewidth=1, alpha=0.5)

# 把 X 轴刻度换成我们计算好的位置和年份
ax1.set_xticks(year_positions)
ax1.set_xticklabels(year_labels, fontsize=12, fontweight='bold')
ax1.set_xlabel('Growing Seasons (May - Sept)', fontsize=13)

# 标题
plt.title('Seasonal Trends (Growing Seasons Only - Stitched Together)', fontsize=15)
plt.tight_layout()
plt.show()

# 图2：两个散点图
plt.figure(figsize=(12, 5))

# Left: Light vs GPP
plt.subplot(1, 2, 1)
plt.scatter(df_season['HYY_META.PAR'], df_season['GPP_uptake'], alpha=0.5, color='#87CEFA')
plt.title('Relation: Light vs GPP')
plt.xlabel('PAR')
plt.ylabel('GPP')

# 右图: Temperature vs GPP
plt.subplot(1, 2, 2)
plt.scatter(df_season['HYY_META.T168'], df_season['GPP_uptake'], alpha=0.5, color='#00BFFF')
plt.title('Relation: Temp vs GPP')
plt.xlabel('Temperature')
plt.ylabel('GPP')

plt.tight_layout()
plt.show()

# Phase 6: Statistical Analysis

print("Phase 6: Statistical Analysis...")

corr = df_season[['GPP_uptake', 'HYY_META.PAR', 'HYY_META.T168']].corr()
r_light = corr.loc['GPP_uptake', 'HYY_META.PAR']
r_temp  = corr.loc['GPP_uptake', 'HYY_META.T168']

print("-" * 30)
print(f"Correlation Coefficient for light: {r_light:.4f}")
print(f"Correlation Coefficient for temperature: {r_temp:.4f}")
print("-" * 30)

if abs(r_light) > abs(r_temp):
    print("Conclusion: Light (PAR) has a greater impact on GPP.")
else:
    print("Conclusion: Temperature has a greater impact on GPP.")