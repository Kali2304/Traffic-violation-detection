"""
Violation Logger for Traffic Violation Detection System
Handles logging of detected violations to CSV file
"""

import pandas as pd
from datetime import datetime
from pathlib import Path
from utils import config




class ViolationLogger:
    """
    Class to handle logging of traffic violations
    """
    
    def __init__(self, log_file=config.LOG_FILE):
        """
        Initialize the violation logger
        
        Args:
            log_file: Path to CSV log file
        """
        self.log_file = Path(log_file)
        self.violations = []
        
        # Create log file with headers if it doesn't exist
        if not self.log_file.exists():
            df = pd.DataFrame(columns=config.LOG_COLUMNS)
            df.to_csv(self.log_file, index=False)
    
    def log_violation(self, frame_number, violation_type, confidence, 
                     location, image_path=None):
        """
        Log a single violation
        
        Args:
            frame_number: Frame number where violation occurred
            violation_type: Type of violation (e.g., 'No Helmet', 'Red Light')
            confidence: Detection confidence score
            location: Bounding box coordinates or position
            image_path: Path to saved screenshot (optional)
        """
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        violation_entry = {
            'timestamp': timestamp,
            'frame_number': frame_number,
            'violation_type': violation_type,
            'confidence': round(confidence, 3),
            'location': str(location),
            'image_path': image_path if image_path else 'N/A'
        }
        
        self.violations.append(violation_entry)
    
    def save_to_csv(self):
        """
        Save all logged violations to CSV file
        """
        if not self.violations:
            print("No violations to save.")
            return
        
        # Create DataFrame from violations list
        df_new = pd.DataFrame(self.violations)
        
        # Append to existing CSV
        if self.log_file.exists():
            df_existing = pd.read_csv(self.log_file)
            df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        else:
            df_combined = df_new
        
        # Save to CSV
        df_combined.to_csv(self.log_file, index=False)
        print(f"✓ Saved {len(self.violations)} violations to {self.log_file}")
        
        # Clear in-memory violations after saving
        self.violations = []
    
    def get_violation_summary(self):
        """
        Get summary statistics of logged violations
        
        Returns:
            dict: Summary statistics
        """
        if not self.log_file.exists():
            return {"total_violations": 0}
        
        df = pd.read_csv(self.log_file)
        
        summary = {
            'total_violations': len(df),
            'by_type': df['violation_type'].value_counts().to_dict(),
            'avg_confidence': round(df['confidence'].mean(), 3),
            'latest_violation': df['timestamp'].iloc[-1] if len(df) > 0 else None
        }
        
        return summary
    
    def print_summary(self):
        """
        Print violation summary to console
        """
        summary = self.get_violation_summary()
        
        print("\n" + "="*50)
        print("VIOLATION DETECTION SUMMARY")
        print("="*50)
        print(f"Total Violations Detected: {summary['total_violations']}")
        
        if 'by_type' in summary:
            print("\nBreakdown by Type:")
            for violation_type, count in summary['by_type'].items():
                print(f"  • {violation_type}: {count}")
        
        if 'avg_confidence' in summary:
            print(f"\nAverage Confidence: {summary['avg_confidence']}")
        
        if summary.get('latest_violation'):
            print(f"Latest Violation: {summary['latest_violation']}")
        
        print("="*50 + "\n")
    
    def clear_logs(self):
        """
        Clear all violation logs (use with caution)
        """
        if self.log_file.exists():
            df = pd.DataFrame(columns=config.LOG_COLUMNS)
            df.to_csv(self.log_file, index=False)
            print("✓ Violation logs cleared.")
    
    def export_violations_by_type(self, violation_type, output_file):
        """
        Export specific type of violations to a separate CSV
        
        Args:
            violation_type: Type to filter (e.g., 'No Helmet')
            output_file: Output CSV file path
        """
        if not self.log_file.exists():
            print("No logs found.")
            return
        
        df = pd.read_csv(self.log_file)
        df_filtered = df[df['violation_type'] == violation_type]
        
        df_filtered.to_csv(output_file, index=False)
        print(f"✓ Exported {len(df_filtered)} '{violation_type}' violations to {output_file}")
    
    def get_violations_by_time_range(self, start_time, end_time):
        """
        Get violations within a specific time range
        
        Args:
            start_time: Start datetime string (YYYY-MM-DD HH:MM:SS)
            end_time: End datetime string (YYYY-MM-DD HH:MM:SS)
        
        Returns:
            DataFrame: Filtered violations
        """
        if not self.log_file.exists():
            return pd.DataFrame()
        
        df = pd.read_csv(self.log_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        mask = (df['timestamp'] >= start_time) & (df['timestamp'] <= end_time)
        return df[mask]