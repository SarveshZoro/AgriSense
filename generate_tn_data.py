import pandas as pd
import numpy as np
import random

# Seed for reproducibility
np.random.seed(42)

# All 38 Districts of Tamil Nadu mapped to realistic dominant soil types
tn_districts = {
    'Ariyalur': 'Red Soil', 'Chengalpattu': 'Clay Soil', 'Chennai': 'Sandy Soil', 
    'Coimbatore': 'Red Soil', 'Cuddalore': 'Alluvial Soil', 'Dharmapuri': 'Red Soil', 
    'Dindigul': 'Red Soil', 'Erode': 'Red Soil', 'Kallakurichi': 'Black Soil', 
    'Kanchipuram': 'Clay Soil', 'Kanyakumari': 'Laterite Soil', 'Karur': 'Red Soil', 
    'Krishnagiri': 'Red Soil', 'Madurai': 'Sandy Soil', 'Mayiladuthurai': 'Alluvial Soil', 
    'Nagapattinam': 'Alluvial Soil', 'Namakkal': 'Red Soil', 'Nilgiris': 'Laterite Soil', 
    'Perambalur': 'Red Soil', 'Pudukkottai': 'Red Soil', 'Ramanathapuram': 'Sandy Soil', 
    'Ranipet': 'Red Soil', 'Salem': 'Red Soil', 'Sivaganga': 'Red Soil', 'Tenkasi': 'Red Soil', 
    'Thanjavur': 'Alluvial Soil', 'Theni': 'Red Soil', 'Thoothukudi': 'Sandy Soil', 
    'Tiruchirappalli': 'Alluvial Soil', 'Tirunelveli': 'Red Soil', 'Tirupathur': 'Red Soil', 
    'Tiruppur': 'Red Soil', 'Tiruvallur': 'Clay Soil', 'Tiruvannamalai': 'Red Soil', 
    'Tiruvarur': 'Alluvial Soil', 'Vellore': 'Red Soil', 'Viluppuram': 'Black Soil', 
    'Virudhunagar': 'Black Soil'
}

crops = ['Rice', 'Sugarcane', 'Cotton', 'Banana', 'Turmeric', 'Coconut', 'Ragi', 'Groundnut']

data = []

# Generate 4 Years (48 months) of data
for year in range(2022, 2026):
    for month in range(1, 13):
        for dist, soil in tn_districts.items():
            # 10 unique data samples per district/month to provide DL variance
            for _ in range(10): 
                crop = random.choice(crops)
                
                # TN Climate Logic: 
                # Hotter in April-June | Rainy in Oct-Dec (NE Monsoon)
                temp = 31 + np.random.uniform(-3, 4)
                if month in [4, 5, 6]: temp += 4  # Summer peak
                if dist == 'Nilgiris': temp -= 8 # Hill station correction
                
                hum = 65 + np.random.uniform(-10, 10)
                if month in [10, 11, 12]: hum += 15 # Monsoon humidity
                
                rain = 40 + np.random.uniform(-20, 50)
                if month in [10, 11, 12]: rain += 160 # Major rainfall
                
                # Water Prediction Target Formula (The "Logic" the AI will learn)
                water = (temp * 16) - (hum * 2.5) - (rain * 1.5) + 800
                if crop in ['Rice', 'Sugarcane']: water += 350 # High-water crops
                water = max(water, 40) # Ensure no negative values
                
                data.append([dist, month, temp, hum, rain, soil, crop, water])

# Create and save DataFrame
df = pd.DataFrame(data, columns=['District', 'Month', 'Temperature', 'Humidity', 'Rainfall', 'Soil_Type', 'Crop_Type', 'Water_Required'])
df.to_csv('tn_agri_4years.csv', index=False)

# Create the UI Lookup table (averages per district/month)
lookup = df.groupby(['District', 'Month', 'Soil_Type']).mean(numeric_only=True).reset_index()
lookup.to_csv('tn_climate_lookup.csv', index=False)

print(f"✅ Success! Generated {len(df)} rows for Tamil Nadu Agricultural AI.")