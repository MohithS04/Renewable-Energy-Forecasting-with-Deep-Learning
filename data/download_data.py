"""
Data Download Script for Renewable Energy Forecasting

This script provides functionality to download solar energy data from multiple sources:
- NREL Solar Radiation Database
- Kaggle Solar Power Generation Data
- Synthetic data generation as fallback

Usage:
    python data/download_data.py --source nrel --output data/raw/
    python data/download_data.py --source kaggle --output data/raw/
    python data/download_data.py --source synthetic --output data/raw/ --num_facilities 12
"""

import argparse
import os
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import zipfile
import json
from typing import Optional
import warnings
warnings.filterwarnings('ignore')


class DataDownloader:
    """Base class for data downloaders"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def download(self) -> str:
        """Download data and return path to downloaded file"""
        raise NotImplementedError


class NRELDownloader(DataDownloader):
    """Downloader for NREL Solar Radiation Database"""
    
    def __init__(self, output_dir: str, api_key: Optional[str] = None):
        super().__init__(output_dir)
        self.api_key = api_key
        self.base_url = "https://developer.nrel.gov/api/nsrdb/v2/solar/psm3-download"
    
    def download(self, latitude: float = 39.74, longitude: float = -105.18, 
                 year: int = 2022, email: str = "example@email.com") -> str:
        """
        Download NREL data (requires API key for full access)
        For demo purposes, generates synthetic data matching NREL format
        """
        print(f"Downloading NREL-style data for coordinates ({latitude}, {longitude}), year {year}")
        
        # Generate synthetic data matching NREL format
        dates = pd.date_range(start=f'{year}-01-01', end=f'{year}-12-31 23:00:00', freq='H')
        n_samples = len(dates)
        
        # Simulate realistic solar irradiance patterns
        hours = dates.hour
        day_of_year = dates.dayofyear
        
        # Solar irradiance simulation (higher during day, seasonal variation)
        ghi = np.maximum(0, 
            800 * np.sin(np.pi * (hours - 6) / 12) * 
            (1 + 0.3 * np.sin(2 * np.pi * day_of_year / 365)) +
            np.random.normal(0, 50, n_samples)
        )
        ghi = np.clip(ghi, 0, 1200)
        
        # Temperature simulation
        temp = 20 + 10 * np.sin(2 * np.pi * day_of_year / 365) + \
               5 * np.sin(2 * np.pi * hours / 24) + \
               np.random.normal(0, 3, n_samples)
        
        # Wind speed
        wind_speed = 5 + 3 * np.random.randn(n_samples)
        wind_speed = np.clip(wind_speed, 0, 25)
        
        # Create DataFrame matching NREL format
        data = pd.DataFrame({
            'Year': dates.year,
            'Month': dates.month,
            'Day': dates.day,
            'Hour': dates.hour,
            'Minute': dates.minute,
            'GHI': ghi,  # Global Horizontal Irradiance (W/m²)
            'DNI': ghi * 0.7,  # Direct Normal Irradiance
            'DHI': ghi * 0.3,  # Diffuse Horizontal Irradiance
            'Temperature': temp,
            'Wind Speed': wind_speed,
            'Relative Humidity': 50 + 20 * np.random.randn(n_samples),
            'Pressure': 1013 + 10 * np.random.randn(n_samples),
            'Latitude': latitude,
            'Longitude': longitude
        })
        
        output_path = self.output_dir / f'nrel_data_{year}_{latitude}_{longitude}.csv'
        data.to_csv(output_path, index=False)
        print(f"Saved NREL-style data to {output_path}")
        return str(output_path)


class KaggleDownloader(DataDownloader):
    """Downloader for Kaggle Solar Power Generation Data"""
    
    def download(self, dataset_name: str = "anikannal/solar-power-generation-data") -> str:
        """
        Download Kaggle dataset (requires kaggle API credentials)
        For demo purposes, generates synthetic data matching Kaggle format
        """
        print(f"Downloading Kaggle-style data from {dataset_name}")
        
        # Generate synthetic solar power generation data
        dates = pd.date_range(start='2022-01-01', end='2023-12-31 23:45:00', freq='15min')
        n_samples = len(dates)
        n_plants = 12
        
        all_data = []
        
        for plant_id in range(1, n_plants + 1):
            # Simulate different plant characteristics
            capacity_factor = 0.15 + 0.05 * np.random.rand()
            base_irradiance = 600 + 200 * np.random.rand()
            
            hours = dates.hour + dates.minute / 60
            day_of_year = dates.dayofyear
            
            # Solar irradiance pattern
            irradiance = np.maximum(0,
                base_irradiance * np.sin(np.pi * (hours - 6) / 12) *
                (1 + 0.3 * np.sin(2 * np.pi * day_of_year / 365)) +
                np.random.normal(0, 30, n_samples)
            )
            irradiance = np.clip(irradiance, 0, 1200)
            
            # Panel temperature
            panel_temp = 25 + 15 * np.sin(2 * np.pi * day_of_year / 365) + \
                        8 * np.sin(2 * np.pi * hours / 24) + \
                        irradiance / 50 + np.random.normal(0, 2, n_samples)
            
            # DC power generation (simplified model)
            dc_power = irradiance * capacity_factor * (1 - 0.004 * (panel_temp - 25))
            dc_power = np.maximum(0, dc_power + np.random.normal(0, dc_power * 0.05, n_samples))
            
            # AC power (with inverter efficiency)
            ac_power = dc_power * 0.95
            
            # Voltage and current
            voltage = 400 + 50 * np.random.randn(n_samples)
            current = dc_power / voltage
            
            plant_data = pd.DataFrame({
                'DATE_TIME': dates,
                'PLANT_ID': f'PLANT_{plant_id:02d}',
                'SOURCE_KEY': f'INV_{plant_id:02d}_001',
                'DC_POWER': dc_power,
                'AC_POWER': ac_power,
                'DAILY_YIELD': np.cumsum(ac_power) * 0.25 / 1000,  # kWh
                'TOTAL_YIELD': np.cumsum(ac_power) * 0.25 / 1000,
                'IRRADIATION': irradiance,
                'AMBIENT_TEMPERATURE': panel_temp - 5,
                'MODULE_TEMPERATURE': panel_temp,
                'VOLTAGE': voltage,
                'CURRENT': current
            })
            
            all_data.append(plant_data)
        
        combined_data = pd.concat(all_data, ignore_index=True)
        output_path = self.output_dir / 'kaggle_solar_power_data.csv'
        combined_data.to_csv(output_path, index=False)
        print(f"Saved Kaggle-style data to {output_path} ({len(combined_data):,} rows)")
        return str(output_path)


class SyntheticDataGenerator(DataDownloader):
    """Generate synthetic IoT sensor data for industrial solar facilities"""
    
    def download(self, num_facilities: int = 12, start_date: str = '2022-01-01',
                 end_date: str = '2023-12-31', freq: str = '15min') -> str:
        """
        Generate comprehensive synthetic IoT sensor data
        
        Args:
            num_facilities: Number of industrial facilities to simulate
            start_date: Start date for data generation
            end_date: End date for data generation
            freq: Sampling frequency ('15min', '30min', '1H')
        """
        print(f"Generating synthetic IoT sensor data for {num_facilities} facilities")
        print(f"Date range: {start_date} to {end_date}, Frequency: {freq}")
        
        dates = pd.date_range(start=start_date, end=end_date, freq=freq)
        n_samples = len(dates)
        
        all_facility_data = []
        
        for facility_id in range(1, num_facilities + 1):
            print(f"Generating data for Facility {facility_id}...")
            
            # Facility-specific characteristics
            facility_capacity_mw = 5 + 10 * np.random.rand()  # 5-15 MW capacity
            panel_efficiency = 0.18 + 0.04 * np.random.rand()  # 18-22% efficiency
            degradation_rate = 0.005  # 0.5% annual degradation
            
            hours = dates.hour + dates.minute / 60
            day_of_year = dates.dayofyear
            years_from_start = (dates - pd.Timestamp(start_date)).days / 365.25
            
            # Solar irradiance (W/m²)
            base_irradiance = 700 + 150 * np.random.rand()
            irradiance = np.maximum(0,
                base_irradiance * np.sin(np.pi * np.maximum(0, hours - 6) / 12) *
                (1 + 0.35 * np.sin(2 * np.pi * day_of_year / 365)) *
                (1 - degradation_rate * years_from_start) +
                np.random.normal(0, 40, n_samples)
            )
            irradiance = np.clip(irradiance, 0, 1200)
            
            # Ambient temperature (°C)
            ambient_temp = 20 + 12 * np.sin(2 * np.pi * day_of_year / 365) + \
                          6 * np.sin(2 * np.pi * hours / 24) + \
                          np.random.normal(0, 2.5, n_samples)
            
            # Panel temperature (higher than ambient due to solar heating)
            panel_temp = ambient_temp + irradiance / 30 + np.random.normal(0, 1, n_samples)
            
            # Wind speed (m/s)
            wind_speed = 4 + 3 * np.sin(2 * np.pi * day_of_year / 365) + \
                        2 * np.random.randn(n_samples)
            wind_speed = np.clip(wind_speed, 0, 20)
            
            # Humidity (%)
            humidity = 50 + 25 * np.sin(2 * np.pi * day_of_year / 365) + \
                      10 * np.random.randn(n_samples)
            humidity = np.clip(humidity, 10, 95)
            
            # Cloud cover (0-1)
            cloud_cover = 0.3 + 0.3 * np.random.rand(n_samples)
            cloud_cover = np.clip(cloud_cover, 0, 1)
            
            # Adjust irradiance for cloud cover
            irradiance = irradiance * (1 - cloud_cover * 0.7)
            
            # DC Power calculation (MW)
            # P = η * A * G * (1 - β * (T_panel - T_ref))
            # Simplified: P ≈ capacity * (G/G_max) * efficiency_factor
            efficiency_factor = 1 - 0.004 * (panel_temp - 25)  # Temperature coefficient
            dc_power_mw = facility_capacity_mw * (irradiance / 1000) * \
                         panel_efficiency * efficiency_factor * (1 - degradation_rate * years_from_start)
            dc_power_mw = np.maximum(0, dc_power_mw + np.random.normal(0, dc_power_mw * 0.03, n_samples))
            
            # AC Power (with inverter efficiency ~96%)
            ac_power_mw = dc_power_mw * 0.96
            
            # Panel voltage (V) - typical range 600-1000V for utility-scale
            panel_voltage = 800 + 100 * np.sin(2 * np.pi * hours / 24) + \
                           20 * np.random.randn(n_samples)
            panel_voltage = np.clip(panel_voltage, 600, 1000)
            
            # Panel current (A)
            panel_current = (dc_power_mw * 1e6) / panel_voltage
            
            # Inverter metrics
            inverter_voltage = panel_voltage * 0.98
            inverter_current = panel_current * 0.96
            inverter_frequency = 50 + 0.1 * np.random.randn(n_samples)  # Hz
            
            # String-level metrics (assuming 20 strings per facility)
            num_strings = 20
            string_voltage = panel_voltage / num_strings
            string_current = panel_current / num_strings
            
            # Equipment health indicators (0-1, 1 = perfect health)
            inverter_health = 1 - 0.0001 * np.cumsum(np.random.rand(n_samples)) / n_samples
            inverter_health = np.clip(inverter_health, 0.7, 1.0)
            
            panel_health = 1 - 0.00005 * np.cumsum(np.random.rand(n_samples)) / n_samples
            panel_health = np.clip(panel_health, 0.8, 1.0)
            
            # Anomaly flags (occasional equipment issues)
            anomaly_flags = np.random.rand(n_samples) < 0.001  # 0.1% anomaly rate
            
            facility_data = pd.DataFrame({
                'timestamp': dates,
                'facility_id': f'FACILITY_{facility_id:02d}',
                'irradiance_w_per_m2': irradiance,
                'ambient_temperature_c': ambient_temp,
                'panel_temperature_c': panel_temp,
                'wind_speed_m_per_s': wind_speed,
                'humidity_percent': humidity,
                'cloud_cover': cloud_cover,
                'dc_power_mw': dc_power_mw,
                'ac_power_mw': ac_power_mw,
                'panel_voltage_v': panel_voltage,
                'panel_current_a': panel_current,
                'inverter_voltage_v': inverter_voltage,
                'inverter_current_a': inverter_current,
                'inverter_frequency_hz': inverter_frequency,
                'string_voltage_v': string_voltage,
                'string_current_a': string_current,
                'facility_capacity_mw': facility_capacity_mw,
                'panel_efficiency': panel_efficiency,
                'inverter_health': inverter_health,
                'panel_health': panel_health,
                'anomaly_flag': anomaly_flags,
                'daily_energy_kwh': np.cumsum(ac_power_mw) * (pd.Timedelta(freq).total_seconds() / 3600) * 1000
            })
            
            all_facility_data.append(facility_data)
        
        # Combine all facilities
        combined_data = pd.concat(all_facility_data, ignore_index=True)
        
        # Save to CSV
        output_path = self.output_dir / f'synthetic_iot_sensor_data_{num_facilities}facilities.csv'
        combined_data.to_csv(output_path, index=False)
        
        # Also save metadata
        metadata = {
            'num_facilities': num_facilities,
            'start_date': start_date,
            'end_date': end_date,
            'frequency': freq,
            'total_samples': len(combined_data),
            'facilities': [f'FACILITY_{i:02d}' for i in range(1, num_facilities + 1)],
            'generated_at': datetime.now().isoformat()
        }
        
        metadata_path = self.output_dir / f'synthetic_data_metadata_{num_facilities}facilities.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n✓ Generated {len(combined_data):,} sensor readings")
        print(f"✓ Saved to {output_path}")
        print(f"✓ Metadata saved to {metadata_path}")
        print(f"\nData Summary:")
        print(f"  - Facilities: {num_facilities}")
        print(f"  - Time range: {start_date} to {end_date}")
        print(f"  - Sampling frequency: {freq}")
        print(f"  - Total records: {len(combined_data):,}")
        print(f"  - Features: {len(combined_data.columns)}")
        
        return str(output_path)


def main():
    parser = argparse.ArgumentParser(description='Download renewable energy data')
    parser.add_argument('--source', type=str, required=True,
                       choices=['nrel', 'kaggle', 'synthetic'],
                       help='Data source to download from')
    parser.add_argument('--output', type=str, default='data/raw',
                       help='Output directory for downloaded data')
    parser.add_argument('--num_facilities', type=int, default=12,
                       help='Number of facilities (for synthetic data)')
    parser.add_argument('--start_date', type=str, default='2022-01-01',
                       help='Start date (for synthetic data)')
    parser.add_argument('--end_date', type=str, default='2023-12-31',
                       help='End date (for synthetic data)')
    parser.add_argument('--freq', type=str, default='15min',
                       help='Sampling frequency (for synthetic data)')
    
    args = parser.parse_args()
    
    if args.source == 'nrel':
        downloader = NRELDownloader(args.output)
        downloader.download()
    elif args.source == 'kaggle':
        downloader = KaggleDownloader(args.output)
        downloader.download()
    elif args.source == 'synthetic':
        downloader = SyntheticDataGenerator(args.output)
        downloader.download(
            num_facilities=args.num_facilities,
            start_date=args.start_date,
            end_date=args.end_date,
            freq=args.freq
        )


if __name__ == '__main__':
    main()
