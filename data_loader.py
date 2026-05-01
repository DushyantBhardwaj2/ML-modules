"""
PHH (Poker Hand History) Parser & Loader

Parses poker hand history files using pokerkit library.
Filters for NLHE hands and extracts action sequences per Data Contract 2.1.

Data Contract 2.1 (Parsed Data Schema):
- hand_id: String (Filename + Hand Index)
- player_id: String (Verified consistent identity)
- street: Int (0:Pre, 1:Flop, 2:Turn, 3:River)
- pot_before: Float (Total chips in pot before the current action)
- bet_amount: Float (The value of the current aggressive action)
- board_cards: List[Str] (Public cards on the table, max 5)
- is_showdown: Boolean (True if hand reached showdown)
- hole_cards: List[Str] (Revealed cards if is_showdown=True, else Empty)
"""

import os
import re
import logging
from pathlib import Path
from typing import Generator, List, Dict, Any, Optional
import pandas as pd
import pokerkit
from collections import defaultdict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PHHParser:
    """Parses Poker Hand History files using pokerkit."""
    
    # Variant code for NLHE (No-Limit Texas Hold'em)
    VARIANT_NLHE = "NT"
    
    def __init__(self, failed_log_path: str = "failed_parses.log"):
        """
        Initialize the PHH parser.
        
        Args:
            failed_log_path: Path to log file for failed parses
        """
        self.failed_log_path = failed_log_path
        self.failed_count = 0
        self.parsed_count = 0
        self.skipped_variant_count = 0
        
    def log_failed_parse(self, filename: str, error: str) -> None:
        """Log a failed parse to file and console."""
        self.failed_count += 1
        log_entry = f"{filename}: {error}"
        
        with open(self.failed_log_path, 'a') as f:
            f.write(log_entry + "\n")
        
        logger.warning(f"Failed to parse {filename}: {error}")
    
    def extract_hand_id(self, filename: str, hand_index: int) -> str:
        """
        Extract a unique hand ID from filename and hand index.
        
        Args:
            filename: Source PHH filename
            hand_index: Zero-based index of hand within file
            
        Returns:
            Unique hand identifier
        """
        base_name = Path(filename).stem
        return f"{base_name}_{hand_index:06d}"
    
    def parse_phh_file(self, file_path: str) -> Generator[Dict[str, Any], None, None]:
        """
        Parse a single PHH file and yield hand actions.
        
        Filters for NLHE hands and extracts action-level data per Data Contract 2.1.
        
        Args:
            file_path: Path to PHH file
            
        Yields:
            Dict with hand action data matching Data Contract 2.1
        """
        filename = Path(file_path).name
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            self.log_failed_parse(filename, f"File read error: {str(e)}")
            return
        
        # Parse with pokerkit
        try:
            hand_histories = pokerkit.HandHistory.loads(content)
        except Exception as e:
            self.log_failed_parse(filename, f"pokerkit parse error: {str(e)}")
            return
        
        # Process each hand in the file
        if not isinstance(hand_histories, list):
            hand_histories = [hand_histories]
        
        for hand_idx, hand in enumerate(hand_histories):
            try:
                # Filter for NLHE (variant check)
                if hand.variant != self.VARIANT_NLHE:
                    self.skipped_variant_count += 1
                    continue
                
                hand_id = self.extract_hand_id(filename, hand_idx)
                
                # Determine if hand reached showdown
                # A hand reaches showdown if there were any revealed hole cards
                is_showdown = False
                hole_cards_dict = {}
                
                # Check if any winnings are non-None (indicates completed hand)
                # If winnings tuple is present, extract hole cards if available
                try:
                    # Iterate through state_actions to find hole card actions
                    for state, action in hand.state_actions:
                        # Actions look like "d dh pX <cards>" for hole card deals
                        if action and isinstance(action, str):
                            if " dh " in action:  # "dh" = deal hole
                                parts = action.split()
                                if len(parts) >= 3:
                                    player_key = parts[1]  # "p1", "p2", "p3"
                                    try:
                                        player_idx = int(player_key[1]) - 1
                                        if player_idx < len(hand.players):
                                            player_name = hand.players[player_idx]
                                            cards_str = parts[2] if len(parts) > 2 else ""
                                            if cards_str and cards_str != "????":
                                                hole_cards_dict[player_name] = [cards_str[i:i+2] for i in range(0, len(cards_str), 2)]
                                    except:
                                        pass
                    
                    # Check if there were any revealed hole cards (non-???? in dh actions)
                    is_showdown = len(hole_cards_dict) > 0
                    
                except:
                    is_showdown = False
                
                # Extract aggressive actions per street
                actions_by_street = self._extract_street_actions(hand, hand.players)
                
                # Yield each action as a separate record
                for action_data in actions_by_street:
                    action_data['hand_id'] = hand_id
                    action_data['is_showdown'] = is_showdown
                    
                    # Add hole cards if available
                    player_id = action_data.get('player_id')
                    if is_showdown and player_id in hole_cards_dict:
                        action_data['hole_cards'] = hole_cards_dict[player_id]
                    else:
                        action_data['hole_cards'] = []
                    
                    yield action_data
                
                self.parsed_count += 1
                
            except Exception as e:
                self.log_failed_parse(filename, f"Hand {hand_idx} error: {str(e)}")
                continue
    
    def _extract_street_actions(self, hand: pokerkit.HandHistory, players: List[str]) -> List[Dict[str, Any]]:
        """
        Extract action-level data from a hand using state_actions.
        
        Returns list of dicts with per-action data matching Data Contract 2.1.
        """
        actions = []
        prev_state = None
        prev_pot = 0
        
        try:
            for state, action in hand.state_actions:
                # Skip initial states without an actor
                if state is None or state.actor_index is None:
                    prev_state = state
                    continue
                
                street_index = state.street_index
                if street_index is None:
                    continue
                
                # Get current pot
                current_pot = sum(p.amount for p in state.pots) if state.pots else 0
                
                # Get the player who just acted (or is about to act)
                actor_index = state.actor_index
                if actor_index >= len(players):
                    continue
                
                actor_name = players[actor_index]
                
                # Get board cards at this street
                board_cards = []
                if state.board_cards:
                    board_cards = [str(card) for card in state.board_cards]
                
                # Check if this was an aggressive action (pot increased)
                pot_increase = current_pot - prev_pot
                
                # Only record aggressive actions
                if pot_increase > 0:
                    action_record = {
                        'player_id': actor_name,
                        'street': street_index,
                        'pot_before': float(prev_pot),
                        'bet_amount': float(pot_increase),
                        'board_cards': board_cards,
                    }
                    actions.append(action_record)
                
                prev_pot = current_pot
                prev_state = state
        
        except Exception as e:
            logger.debug(f"Error extracting actions: {str(e)}")
        
        return actions
    
    def parse_directory(
        self, 
        directory: str, 
        pattern: str = "*.phh",
        limit: Optional[int] = None
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Parse all PHH files in a directory.
        
        Args:
            directory: Path to directory containing PHH files
            pattern: Glob pattern for files to parse (default: *.phh)
            limit: Maximum number of files to parse (None = unlimited)
            
        Yields:
            Hand action records
        """
        path = Path(directory)
        files = sorted(path.glob(pattern))
        
        if limit:
            files = files[:limit]
        
        logger.info(f"Found {len(files)} PHH files in {directory}")
        
        for file_path in files:
            logger.info(f"Parsing {file_path.name}...")
            yield from self.parse_phh_file(str(file_path))
        
        # Log summary
        logger.info(f"\n=== Parse Summary ===")
        logger.info(f"Successfully parsed: {self.parsed_count} hands")
        logger.info(f"Failed: {self.failed_count} hands")
        logger.info(f"Skipped (non-NLHE): {self.skipped_variant_count} hands")
    
    def to_dataframe(
        self, 
        records: List[Dict[str, Any]]
    ) -> pd.DataFrame:
        """
        Convert parsed records to pandas DataFrame.
        
        Args:
            records: List of hand action dicts
            
        Returns:
            DataFrame with columns matching Data Contract 2.1
        """
        df = pd.DataFrame(records)
        
        # Ensure correct dtypes
        expected_columns = {
            'hand_id': 'object',
            'player_id': 'object',
            'street': 'int32',
            'pot_before': 'float64',
            'bet_amount': 'float64',
            'board_cards': 'object',
            'is_showdown': 'bool',
            'hole_cards': 'object',
        }
        
        for col, dtype in expected_columns.items():
            if col in df.columns:
                try:
                    df[col] = df[col].astype(dtype)
                except Exception as e:
                    logger.warning(f"Could not convert {col} to {dtype}: {str(e)}")
        
        return df


def load_phh_files(
    data_dir: str,
    pattern: str = "*.phh",
    limit: Optional[int] = None,
    output_parquet: Optional[str] = None
) -> pd.DataFrame:
    """
    High-level function to load and parse PHH files.
    
    Args:
        data_dir: Directory containing PHH files
        pattern: Glob pattern for files
        limit: Maximum number of files to parse
        output_parquet: Optional path to save DataFrame as parquet
        
    Returns:
        DataFrame with parsed poker hand data
    """
    parser = PHHParser()
    
    records = []
    for record in parser.parse_directory(data_dir, pattern, limit):
        records.append(record)
    
    df = parser.to_dataframe(records)
    
    if output_parquet:
        df.to_parquet(output_parquet, index=False)
        logger.info(f"Saved {len(df)} records to {output_parquet}")
    
    return df


if __name__ == "__main__":
    # Example usage
    data_dir = "./poker-hand-histories/data"
    
    # Parse first 5 files
    df = load_phh_files(
        data_dir=data_dir,
        limit=5,
        output_parquet="./parsed_hands.parquet"
    )
    
    print(f"\nDataFrame shape: {df.shape}")
    print(f"\nFirst few records:")
    print(df.head())
    print(f"\nData types:")
    print(df.dtypes)
    print(f"\nValue distribution:")
    print(df.describe())
