"""Data loading and preprocessing utilities
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from typing import Optional, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """
    Handles loading and basic preprocessing of employee message data
    """
    
    def __init__(self, file_path: str):
        """
        Initialize DataLoader
        
        Args:
            file_path: Path to the CSV file
        """
        self.file_path = Path(file_path)
        self.df = None
        
    def load_data(self) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Returns:
            DataFrame containing the employee messages
        """
        try:
            logger.info(f"Loading data from {self.file_path}")
            
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
            
            for encoding in encodings:
                try:
                    self.df = pd.read_csv(self.file_path, encoding=encoding)
                    logger.info(f"Successfully loaded data with {encoding} encoding")
                    break
                except UnicodeDecodeError:
                    continue
                    
            if self.df is None:
                raise ValueError("Could not load data with any encoding")
            
            logger.info(f"Loaded {len(self.df)} records")
            logger.info(f"Columns: {list(self.df.columns)}")
            
            return self.df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def validate_data(self) -> Tuple[bool, list]:
        """
        Validate the loaded data
        
        Returns:
            Tuple of (is_valid, list of issues)
        """
        issues = []
        
        # Check if data is loaded
        if self.df is None:
            issues.append("Data not loaded")
            return False, issues
        
        # Expected columns (adjust based on your actual data)
        required_columns = ['employee_id', 'message', 'timestamp']
        
        # Check for required columns
        missing_cols = set(required_columns) - set(self.df.columns)
        if missing_cols:
            issues.append(f"Missing columns: {missing_cols}")
        
        # Check for null values
        null_counts = self.df.isnull().sum()
        if null_counts.any():
            issues.append(f"Null values found: {null_counts[null_counts > 0].to_dict()}")
        
        # Check for duplicate messages
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            issues.append(f"Found {duplicates} duplicate rows")
        
        is_valid = len(issues) == 0
        return is_valid, issues
    
    def preprocess_data(self) -> pd.DataFrame:
        """
        Perform basic preprocessing
        
        Returns:
            Preprocessed DataFrame
        """
        if self.df is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        logger.info("Starting data preprocessing")
        
        # Make a copy
        df = self.df.copy()
        
        # Normalize common column name variants
        if 'comment' in df.columns and 'message' not in df.columns:
            df = df.rename(columns={'comment': 'message'})
        if 'date' in df.columns and 'timestamp' not in df.columns:
            df = df.rename(columns={'date': 'timestamp'})
        
        # Convert timestamp to datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['date'] = df['timestamp'].dt.date
            df['year'] = df['timestamp'].dt.year
            df['month'] = df['timestamp'].dt.month
            df['year_month'] = df['timestamp'].dt.to_period('M')
        
        # Clean message text
        if 'message' in df.columns:
            df['message'] = df['message'].astype(str).str.strip()
            df['message_length'] = df['message'].str.len()
            df['word_count'] = df['message'].str.split().str.len()
        
        # Sort by timestamp
        if 'timestamp' in df.columns:
            df = df.sort_values('timestamp').reset_index(drop=True)
        
        logger.info("Preprocessing complete")
        
        self.df = df
        return df
    
    def get_data_summary(self) -> dict:
        """
        Get summary statistics of the data
        
        Returns:
            Dictionary with summary statistics
        """
        if self.df is None:
            raise ValueError("No data loaded")
        
        summary = {
            'total_records': len(self.df),
            'total_employees': self.df['employee_id'].nunique() if 'employee_id' in self.df.columns else 0,
            'date_range': {
                'start': self.df['timestamp'].min() if 'timestamp' in self.df.columns else None,
                'end': self.df['timestamp'].max() if 'timestamp' in self.df.columns else None
            },
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict()
        }
        
        return summary

    @staticmethod
    def create_sample_data(output_path: str, n_employees: int = 20, 
                          n_messages: int = 500) -> pd.DataFrame:
        """
        Create sample employee message data for testing
        
        Args:
            output_path: Path to save the sample data
            n_employees: Number of employees
            n_messages: Number of messages
            
        Returns:
            DataFrame with sample data
        """
        np.random.seed(42)
        
        # Generate employee IDs
        employees = [f'EMP{str(i).zfill(3)}' for i in range(1, n_employees + 1)]
        
        # Sample messages for each sentiment
        positive_messages = [
            "Great job on the project! Really impressed with the results.",
            "I'm excited about the new initiative we're starting.",
            "Thank you for your help, it made a big difference.",
            "The team collaboration has been excellent this month.",
            "Looking forward to working on the upcoming features.",
            "Proud of what we accomplished together.",
            "This is exactly what we needed, well done!",
            "Love the direction we're heading in.",
        ]
        
        negative_messages = [
            "Frustrated with the lack of communication.",
            "This process is taking way too long.",
            "Not happy with how this was handled.",
            "Feeling overwhelmed with the workload.",
            "The tools we're using are not efficient.",
            "Disappointed with the outcome of the meeting.",
            "This could have been done much better.",
            "Struggling to meet these unrealistic deadlines.",
        ]
        
        neutral_messages = [
            "Meeting scheduled for 3 PM tomorrow.",
            "Updated the documentation as requested.",
            "Please review the attached report.",
            "Forwarding the email for your reference.",
            "Confirming receipt of your message.",
            "The file has been uploaded to the shared drive.",
            "Let me know if you need any clarifications.",
            "Here are the details you requested.",
        ]
        
        # Generate data
        data = []
        start_date = pd.Timestamp('2024-01-01')
        
        for i in range(n_messages):
            employee = np.random.choice(employees)
            days_offset = np.random.randint(0, 365)
            timestamp = start_date + pd.Timedelta(days=days_offset, 
                                                   hours=np.random.randint(0, 24),
                                                   minutes=np.random.randint(0, 60))
            
            # Randomly select sentiment type
            sentiment_choice = np.random.choice(['positive', 'negative', 'neutral'], 
                                               p=[0.4, 0.3, 0.3])
            
            if sentiment_choice == 'positive':
                message = np.random.choice(positive_messages)
            elif sentiment_choice == 'negative':
                message = np.random.choice(negative_messages)
            else:
                message = np.random.choice(neutral_messages)
            
            data.append({
                'employee_id': employee,
                'message': message,
                'timestamp': timestamp
            })
        
        # Create DataFrame
        df = pd.DataFrame(data)
        df = df.sort_values('timestamp').reset_index(drop=True)
        
        # Save to file
        df.to_csv(output_path, index=False)
        logger.info(f"Sample data created and saved to {output_path}")
        
        return df
