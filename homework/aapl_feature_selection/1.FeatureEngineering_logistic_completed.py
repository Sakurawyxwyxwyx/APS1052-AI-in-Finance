"""
Learn to process 198 raw Lee Ready indicators from the WRDS TAQ "Milisecond Tools" Table
Using Rules of Thumb from Master's book (Statistically Sound Indicators)
See: IndicatorProcessingRecipe.pptx
The raw indicators are already downloaded in AAPL_DailyMillisecond.csv
"""

"""
Instructions: complete the lines with #####
"""

import pandas as pd
import numpy as np
# import talib as ta

pd.set_option('mode.use_inf_as_na', True)

df = pd.read_csv("AAPL_DailyMillisecond.csv")
df['DATE'] = pd.to_datetime(df['DATE'])
df['DATE']=df['DATE'].dt.strftime('%Y%m%d')

df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(0)


#df['DAY_RETURN'] = np.log(df.CPrc) - np.log(df.OPrc)  #trading during the day only
#df['DAY_RETURN'] = df.DAY_RETURN.shift(-1)

#df['DAY_RETURN'] = np.log(df.CPrc) - np.log(df.CPrc.shift(1)) #trading the close
#df['DAY_RETURN'] = df.DAY_RETURN.shift(-1)

df['DAY_RETURN'] = np.log(df.OPrc) - np.log(df.OPrc.shift(1)) #trading the open
df['DAY_RETURN'] = df.DAY_RETURN.shift(-2)


#drop date objects distinct from DATE
for i in list(df.columns.to_list()):   
    if (i != "DATE"):
        if (df[i].dtype == 'object'):
            df.drop([i], axis=1, inplace=True)
print(df.shape)

#Loop A
#Volume like Lee Ready indicators
#Use the recipe for volume like quantities in slide 1 of IndicatorProcessingRecipe.pptx
volume_cols = []
for i in list(df.columns.to_list()):   
    if any(x in i for x in ["NumTrades", "total_n", "Vol", "n_", "_n_", "_vol", "total_trade", "total_vol"]):
        mean_short = df[i].rolling(window=10).mean() #use a simple moving average with a short lookback, e.g 10. You could shift(1) but don't do it since we shifted the target by -2 above
        mean_long = df[i].rolling(window=200).mean() #use the same syntax as previous line but use a long lookback, e.g. 200. You could shift(1) but don't do it since we shifted the target by -2 above
        oscillator = mean_short / mean_long #define the oscillator for a volume-like quantity
        df[i] = oscillator
        df[i] = np.log1p(df[i]) #take the log of the oscillator
        volume_cols.append(i)

#Loop B:
#Price like Lee Ready indicators         
#Use the recipe for price  like quantities in slide 1 of IndicatorProcessingRecipe.pptx
for i in list(df.columns.to_list()):
    if i not in volume_cols and i != "DAY_RETURN" and df[i].dtype != 'object':
       if df[i].dtype in ['int64', 'float64']:
           df[i] = np.log1p(df[i]) #take the log part
           mean_short = df[i].ewm(span=1).mean() #stands for Log(P) in the numerator (span=1 is doing nothing, but don't change it). You could shift(1) but don't do it since we shifted the target by -2 above
           mean_long = df[i].ewm(span=10).mean() #use the same syntax as in the previous line but with span=other short value, e,g, 10. You could shift(1) but don't do it since we shifted the target by -2 above
           oscillator = mean_short - mean_long #define the oscillator for a price-like quantity
           quantile_25 = oscillator.rolling(100).quantile(0.25) #use a long lookback for the iqr as in the slide
           quantile_75 = oscillator.rolling(100).quantile(0.75) #define the quantile_75 using the same syntax as in the previous line but changing the quantile
           iqr = quantile_75 - quantile_25 #define the iqr  as difference between 25 and 75 quantiles
           df[i] = oscillator / iqr #divide the oscillator by iqr to scale it
                 
print(df.shape)

#this way of truncating using the whole df introduces a little look-ahead bias, however we will keep it for simplicity
def quantile_filter_df(df, low=0.01, high=0.99, mode="clip", coerce_numeric=True):
    """
    mode = 'clip' -> truncate each numeric column to [q_low, q_high]
    mode = 'drop' -> drop rows where ANY numeric column lies outside [q_low, q_high]
    """
    if mode not in {"clip", "drop"}:
        raise ValueError("mode must be 'clip' or 'drop'")

    # Decide which columns to process
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if coerce_numeric:
        # Try to coerce non-numeric cols into numeric (creating NaNs where needed)
        for col in df.columns.difference(num_cols):
            coerced = pd.to_numeric(df[col], errors="coerce")
            if coerced.notna().any():  # only keep if it produces some numeric
                df[col] = coerced
                num_cols.append(col)

    num_cols = list(dict.fromkeys(num_cols))  # de-duplicate while preserving order
    result = df.copy()

    if not num_cols:
        # nothing numeric to process
        return result

    if mode == "clip":
        for col in num_cols:
            s = result[col]
            # Correct way to get the two quantiles:
            q_low = s.quantile(low)
            q_high = s.quantile(high)
            result[col] = s.clip(lower=q_low, upper=q_high)
        return result

    # mode == 'drop'
    mask_all = pd.Series(True, index=result.index)
    for col in num_cols:
        s = result[col]
        q_low = s.quantile(low)
        q_high = s.quantile(high)
        # Avoid 'inclusive' compatibility issues across pandas versions:
        mask_col = s.ge(q_low) & s.le(q_high)
        mask_all &= mask_col

    return result[mask_all]

df = quantile_filter_df(df) #use the quantile_filter_df function on df, to truncate the outliers

if True:    
    #Pay attention to the tails only.
    #Break the indicators into two, as in slide 2-5 of IndicatorProcessingRecipe.pptx
    
    #use a fraction of the train data only to filter the non-tail data
    h = int(.50*(df.shape[0])) #our test set will be 50% of the data, so we fit on the first 50% of the data
    #tails only
    for i in df.columns.to_list():   
        if (i != "DATE"):
            if (i != "DAY_RETURN"):
                #only the extreme tails matter
                l = df.iloc[:h,:][i].quantile(0.10) #define the lowest bound 'l' with the 0.10 quantile
                u = df.iloc[:h,:][i].quantile(0.90)  #define the lowest bound 'u' with the 0.90 quantile
                df["-"+i] = np.where(( (df[i]< l)) ,df[i], 0) #first feature for the lower half values
                df[i] = np.where(( (df[i]> u)) ,df[i], 0) #second feature for the upper half values
                       
print(df.shape) #we have duplicated the number of indicators, so we shall need to do feature selection later

df = df.iloc[50:]
df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(0)

df.to_csv("AAPL_DailyMillisecondWTarget_Indicators.csv")

