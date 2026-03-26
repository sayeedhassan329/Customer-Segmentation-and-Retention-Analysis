import hashlib
import pandas as pd
from typing import Dict, List


class Anonymizer:
    def __init__(self, salt: str = 'default_salt', hash_length: int = 16):
        self.salt = salt
        self.hash_length = hash_length
        self._mapping: Dict[str, str] = {}

    def anonymize_customer_id(self, customer_id: str) -> str:
        salted_id = f"{self.salt}_{customer_id}"
        hash_object = hashlib.sha256(salted_id.encode())
        hashed_id = hash_object.hexdigest()[:self.hash_length]
        return f"cust_{hashed_id}"

    def anonymize_dataframe(
        self, 
        df: pd.DataFrame, 
        columns: List[str]
    ) -> pd.DataFrame:
        df_copy = df.copy()
        for col in columns:
            if col in df_copy.columns:
                df_copy[col] = df_copy[col].apply(self.anonymize_customer_id)
        return df_copy

    def create_anonymization_mapping(
        self, 
        original_ids: List[str]
    ) -> Dict[str, str]:
        mapping = {}
        for original_id in original_ids:
            mapping[original_id] = self.anonymize_customer_id(original_id)
        self._mapping = mapping
        return mapping

    def save_mapping(self, filepath: str) -> None:
        if self._mapping:
            pd.DataFrame([
                {'original_id': k, 'anonymized_id': v} 
                for k, v in self._mapping.items()
            ]).to_csv(filepath, index=False)

    def get_anonymized_id(self, original_id: str) -> str:
        return self._mapping.get(original_id, self.anonymize_customer_id(original_id))
