import json
from pathlib import Path
import pandas as pd
import numpy as np
import pandas as pd 



def load_competitions(repo_root: str | Path) -> tuple[pd.DataFrame, dict]:
    """
    Load StatsBomb Open Data competitions.json and return:
      (1) competitions dataframe
      (2) a small summary dict you can print or log

    Parameters
    ----------
    repo_root : str | Path
        Path to the *root* of the statsbomb/open-data repository clone.

    Returns
    -------
    competitions_df : pd.DataFrame
    summary : dict
    """
    repo_root = Path(repo_root)
    comp_path = repo_root / "data" / "competitions.json"

    if not comp_path.exists():
        raise FileNotFoundError(
            f"Could not find {comp_path}. "
            "Make sure repo_root points to the cloned statsbomb/open-data directory."
        )

    competitions_data = json.loads(comp_path.read_text(encoding="utf-8"))
    competitions_df = pd.DataFrame(competitions_data)

    # These column names are stable in the open-data schema (gender was added in v1.1). :contentReference[oaicite:5]{index=5}
    summary = {
        "entries_competitions_json": len(competitions_df),  # competition-season entries
        "unique_competitions": competitions_df["competition_name"].nunique(),
        "unique_seasons": competitions_df["season_name"].nunique(),
        "countries": competitions_df["country_name"].nunique(),
        "genders": competitions_df["competition_gender"].value_counts(dropna=False).to_dict(),
    }

    return competitions_df, summary


def load_events(repo_root: str | Path, events_subdir: str = "data/events", limit_files: int | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Load StatsBomb Open Data event JSON files and return:
      (1) events dataframe (flattened with `pd.json_normalize`)
      (2) a small summary dict you can print or log

    Parameters
    ----------
    repo_root : str | Path
        Path to the *root* of the statsbomb/open-data repository clone.
    events_subdir : str
        Relative path under `repo_root` where event files live (default: "data/events").
    limit_files : int | None
        If provided, limit the number of files read (useful for quick tests).

    Returns
    -------
    events_df : pd.DataFrame
    summary : dict
    """
    repo_root = Path(repo_root)
    events_dir = repo_root / events_subdir

    if not events_dir.exists():
        raise FileNotFoundError(
            f"Could not find {events_dir}. "
            "Make sure repo_root points to the cloned statsbomb/open-data directory."
        )

    files = sorted(events_dir.glob("*.json"))
    if limit_files is not None:
        files = files[:limit_files]

    records: list[dict] = []
    for f in files:
        raw = json.loads(f.read_text(encoding="utf-8"))
        # Each events file is a list of event dicts; attach match id if missing
        for evt in raw:
            if "match_id" not in evt:
                try:
                    evt["match_id"] = int(f.stem)
                except Exception:
                    evt["match_id"] = f.stem
            records.append(evt)

    if len(records) == 0:
        events_df = pd.DataFrame()
    else:
        # Flatten nested fields like type.name, team.name, etc.
        events_df = pd.json_normalize(records, sep='.')

    total_events = len(records)
    unique_matches = int(events_df['match_id'].nunique()) if not events_df.empty and 'match_id' in events_df.columns else 0

    # Event type counts (if available)
    event_types = {}
    if 'type.name' in events_df.columns:
        event_types = events_df['type.name'].value_counts().to_dict()

    # Spatial coverage (check for location column or location.0)
    spatial_pct = None
    if not events_df.empty:
        if 'location' in events_df.columns:
            spatial_pct = 100 * events_df['location'].notna().sum() / len(events_df)
        elif 'location.0' in events_df.columns:
            spatial_pct = 100 * events_df['location.0'].notna().sum() / len(events_df)

    summary = {
        'events_files': len(files),
        'total_events': total_events,
        'unique_matches': unique_matches,
        'unique_event_types': len(event_types),
        'event_types': event_types,
        'spatial_coverage_percentage': spatial_pct,
    }

    print("=== EVENTS LOAD SUMMARY ===")
    print(f"Files read: {len(files)}")
    print(f"Total events: {total_events}")
    print(f"Unique matches: {unique_matches}")
    if spatial_pct is not None:
        print(f"Spatial coverage: {spatial_pct:.1f}%")

    return events_df, summary


def analyze_competitions_hierarchy(competitions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize the competitions hierarchy encoded in competitions.json
    Returns a dictionary so you can log it, print it, or reuse it in later sections.
    """
    comp_counts = competitions_df["competition_name"].value_counts()
    seaasons_per_comp = comp_counts.to_numpy()

    summary = {
        "top_competitions_by_seasons": comp_counts.head(10),
        "seasons_per_competition": {
            "mean": float(np.mean(seaasons_per_comp)),
            "median": float(np.median(seaasons_per_comp)),
            "min": int(np.min(seaasons_per_comp)),
            "max": int(np.max(seaasons_per_comp)),
            "std": float(np.std(seaasons_per_comp)),
        },
    }

    print("=== COMPETITIONS HIERARCHY SUMMARY ===")
    print("Top 10 competitions by number of seasons:")
    for comp, count in summary["top_competitions_by_seasons"].items():
        print(f"  {comp}: {count} seasons")
    stats = summary["seasons_per_competition"]
    print(
        "\nSeasons per competition stats: "
        f"mean={stats['mean']:.2f}, median={stats['median']}, "
        f"min={stats['min']}, max={stats['max']}, std={stats['std']:.2f}"
    )

def analyze_360_coverage(competitions_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze which competitions have StatsBomb 360 data coverage.
    Returns a DataFrame summarizing the findings.
    """
    has_360 = competitions_df[competitions_df['match_available_360'].notna()]
    print("===STATSBOMB 360 COVERAGE SUMMARY===")
    print(f"Competitions with 360 data: {len(has_360)}")
    if len(has_360) > 0: 
        for _, row in has_360.iterrows():
            print(f" {row['competition_name']} {row['season_name']}")
        has_360['year'] = has_360['season_name'].str.extract('(\d{4})', expand=False).astype(float)
        year_analysis = has_360.groupby('year').size()
        print(f"\n360 Data Temporal Distribution:")
        for year, count in year_analysis.items():
            if not np.isnan(year):
                print(f" {int(year)}: {count} competition")

    return {
        'total_360_competitions': len(has_360),
        'coverage_percentage': 100 * len(has_360) / len(competitions_df),
        '360_competitions': has_360[['competition_name', 'season_name', 'match_available_360']]
    }                  
    

def analyze_data_structure(data_path):
    """
    Analyze the file structure and organizational hierarchy of StatsBomb data 

    Parameters: 

    data_path(str): Path to StatsBomb data directory 

    Returns:

    dict: Structural analysis with file counts and organization metrics 

    """
    from pathlib import Path 


    data_dir = Path(data_path) / "data"

    structure_analysis = {
        'competitions_file': (data_dir / "competitions.json").exists(),
        'events_dir': (data_dir / "events").exists(),
        'lineups_dir': (data_dir / "lineups").exists(),
        'matches_dir': (data_dir / "matches").exists(),
        'three_sixty_dir': (data_dir / "three-sixty").exists()

    }

    print(f" Count files in each directory")
    if structure_analysis['events_dir']:
        events_count = len(list((data_dir / "events").glob("*.json")))
        print(f"\nFile Counts:")
        print(f" Event files: { events_count }")

        if structure_analysis['lineups_dir']:
            lineups_count = len(list((data_dir / "lineups").glob("*.json")))
            print(f" Lineup files: {lineups_count}")

        if structure_analysis['three_sixty_dir']:
            three_sixty_count = len(list((data_dir / "three-sixty").glob("*.json")))
            print(f"  360 tracking files: {three_sixty_count}")
    return structure_analysis


def analyze_event_structure(data_path, match_id):
    """
    Detailed analysis of event data structure and mathematical properties.
    
    Parameters:
    data_path (str): Path to StatsBomb data
    match_id (int): Specific match identifier
    
    Returns:
    dict: Comprehensive event structure analysis
    """
    events_path = Path(data_path) / "data" / "events" / f"{match_id}.json"
    
    if not events_path.exists():
        return {"error": f"Events file not found for match {match_id}"}
    
    with open(events_path, 'r', encoding='utf-8') as f:
        events_data = json.load(f)
    
    events_df = pd.DataFrame(events_data)
    
    print("=== EVENT DATA STRUCTURE ANALYSIS ===")
    print(f"Match ID: {match_id}")
    print(f"Total events: {len(events_df)} = n_m")
    print(f"Event schema dimensions: {events_df.shape}")
    print(f"Column count: {len(events_df.columns)}")
    
    # Event type distribution analysis
    if 'type' in events_df.columns:
        event_types = events_df['type'].apply(
            lambda x: x['name'] if isinstance(x, dict) else str(x)
        ).value_counts()
        
        print(f"\nEvent Type Distribution (|E_type|):")
        print(f"Unique event types: {len(event_types)}")
        
        # Top 10 most frequent events
        for event_type, count in event_types.head(10).items():
            percentage = (count / len(events_df)) * 100
            print(f"  {event_type}: {count} ({percentage:.1f}%)")
        
        # Statistical analysis of event frequencies
        frequencies = event_types.values
        print(f"\nFrequency Statistics:")
        print(f"  Mean events per type: {np.mean(frequencies):.1f}")
        print(f"  Median events per type: {np.median(frequencies):.1f}")
        print(f"  Standard deviation: {np.std(frequencies):.1f}")
    
    # Spatial data availability analysis
    spatial_events = events_df[events_df['location'].notna()]
    spatial_coverage = len(spatial_events) / len(events_df) * 100
    
    print(f"\nSpatial Data Coverage:")
    print(f"  Events with location: {len(spatial_events)} / {len(events_df)} ({spatial_coverage:.1f}%)")
    
    # Temporal structure analysis
    if 'minute' in events_df.columns and 'second' in events_df.columns:
        temporal_analysis = {
            'min_minute': events_df['minute'].min(),
            'max_minute': events_df['minute'].max(),
            'periods': events_df['period'].nunique() if 'period' in events_df.columns else 'Unknown'
        }
        
        print(f"\nTemporal Structure:")
        print(f"  Time range: {temporal_analysis['min_minute']}' to {temporal_analysis['max_minute']}'")
        print(f"  Periods: {temporal_analysis['periods']}")
    
    return {
        "events_df": events_df,
        "total_events": len(events_df),
        "event_types": event_types if 'type' in events_df.columns else {},
        "spatial_coverage": spatial_coverage,
        "schema_columns": list(events_df.columns)
    }


def analyze_coordinate_system(events_df):
    """
    Analyze the StatsBomb coordinate system and spatial data properties.
    
    Parameters:
    events_df (pd.DataFrame): Events data with location information
    
    Returns:
    dict: Spatial coordinate analysis with mathematical properties
    """
    # Extract location data
    locations = []
    for _, event in events_df.iterrows():
        location = event.get('location')
        if location and isinstance(location, list) and len(location) >= 2:
            locations.append([location[0], location[1]])
    
    if not locations:
        return {"error": "No valid location data found"}
    
    locations_array = np.array(locations)
    x_coords = locations_array[:, 0]
    y_coords = locations_array[:, 1]
    
    print("=== COORDINATE SYSTEM ANALYSIS ===")
    print("Pitch Dimensions: 120 × 80 units")
    
    # Statistical analysis of coordinates
    print(f"\nX-Coordinate Statistics:")
    print(f"  Range: [{np.min(x_coords):.1f}, {np.max(x_coords):.1f}]")
    print(f"  Mean: {np.mean(x_coords):.1f}")
    print(f"  Standard deviation: {np.std(x_coords):.1f}")
    
    print(f"\nY-Coordinate Statistics:")
    print(f"  Range: [{np.min(y_coords):.1f}, {np.max(y_coords):.1f}]")
    print(f"  Mean: {np.mean(y_coords):.1f}")
    print(f"  Standard deviation: {np.std(y_coords):.1f}")
    
    # Boundary validation
    x_valid = np.all((x_coords >= 0) & (x_coords <= 120))
    y_valid = np.all((y_coords >= 0) & (y_coords <= 80))
    
    print(f"\nBoundary Validation:")
    print(f"  X-coordinates within [0, 120]: {x_valid}")
    print(f"  Y-coordinates within [0, 80]: {y_valid}")
    
    # Spatial density analysis
    pitch_area = 120 * 80  # Total pitch area
    events_per_unit = len(locations) / pitch_area
    
    print(f"\nSpatial Density:")
    print(f"  Total events with location: {len(locations)}")
    print(f"  Events per unit area: {events_per_unit:.4f}")
    
    return {
        "total_locations": len(locations),
        "x_stats": {"min": np.min(x_coords), "max": np.max(x_coords), 
                   "mean": np.mean(x_coords), "std": np.std(x_coords)},
        "y_stats": {"min": np.min(y_coords), "max": np.max(y_coords), 
                   "mean": np.mean(y_coords), "std": np.std(y_coords)},
        "boundary_valid": x_valid and y_valid,
        "spatial_density": events_per_unit
    }


def analyze_data_completeness(events_df):
    """
    Analysis of data completeness and missing value patterns.
    
    Parameters:
    events_df (pd.DataFrame): Events data for completeness analysis
    
    Returns:
    dict: Missing data analysis with mathematical characterization
    """
    print("=== DATA COMPLETENESS ANALYSIS ===")
    
    # Overall completeness
    total_cells = events_df.size
    missing_cells = events_df.isnull().sum().sum()
    completeness = (total_cells - missing_cells) / total_cells * 100
    
    print(f"Overall Data Completeness: {completeness:.2f}%")
    print(f"Total data points: {total_cells:,}")
    print(f"Missing data points: {missing_cells:,}")
    
    # Column-wise missingness analysis
    missing_by_column = events_df.isnull().sum().sort_values(ascending=False)
    non_zero_missing = missing_by_column[missing_by_column > 0]
    
    if len(non_zero_missing) > 0:
        print(f"\nColumns with Missing Data:")
        for column, missing_count in non_zero_missing.head(10).items():
            missing_percentage = (missing_count / len(events_df)) * 100
            print(f"  {column}: {missing_count} ({missing_percentage:.1f}%)")
    else:
        print(f"\nNo missing data detected in primary columns.")
    
    # Critical field completeness
    critical_fields = ['id', 'minute', 'second', 'type', 'team']
    critical_completeness = {}
    
    print(f"\nCritical Field Completeness:")
    for field in critical_fields:
        if field in events_df.columns:
            missing = events_df[field].isnull().sum()
            completeness = (len(events_df) - missing) / len(events_df) * 100
            critical_completeness[field] = completeness
            print(f"  {field}: {completeness:.1f}% complete")
    
    # Spatial data completeness patterns
    location_missing = events_df['location'].isnull().sum() if 'location' in events_df.columns else len(events_df)
    location_completeness = (len(events_df) - location_missing) / len(events_df) * 100
    
    print(f"\nSpatial Data Completeness:")
    print(f"  Location data: {location_completeness:.1f}% complete")
    
    return {
        "overall_completeness": completeness,
        "missing_by_column": missing_by_column.to_dict(),
        "critical_completeness": critical_completeness,
        "spatial_completeness": location_completeness
    }


def analyze_statistical_properties(events_df):
    """
    Analyze statistical properties and mathematical characteristics of event data.
    
    Parameters:
    events_df (pd.DataFrame): Events data for statistical analysis
    
    Returns:
    dict: Statistical analysis with distribution characteristics
    """
    print("=== STATISTICAL PROPERTIES ANALYSIS ===")
    
    # Event type frequency distribution
    if 'type' in events_df.columns:
        event_types = events_df['type'].apply(
            lambda x: x['name'] if isinstance(x, dict) else str(x)
        ).value_counts()
        
        frequencies = event_types.values
        
        # Distribution statistics
        print(f"Event Frequency Distribution:")
        print(f"  Number of event types: {len(event_types)}")
        print(f"  Mean frequency: {np.mean(frequencies):.2f}")
        print(f"  Median frequency: {np.median(frequencies):.2f}")
        print(f"  Standard deviation: {np.std(frequencies):.2f}")
        print(f"  Skewness: {pd.Series(frequencies).skew():.2f}")
        print(f"  Kurtosis: {pd.Series(frequencies).kurtosis():.2f}")
        
        # Power law analysis
        log_ranks = np.log(np.arange(1, len(frequencies) + 1))
        log_frequencies = np.log(frequencies)
        correlation = np.corrcoef(log_ranks, log_frequencies)[0, 1]
        
        print(f"  Log-log correlation: {correlation:.3f}")
        
        # Gini coefficient for frequency inequality
        sorted_freq = np.sort(frequencies)
        n = len(sorted_freq)
        cumsum = np.cumsum(sorted_freq)
        gini = (n + 1 - 2 * np.sum(cumsum) / cumsum[-1]) / n
        
        print(f"  Gini coefficient: {gini:.3f}")
    
    # Temporal distribution analysis
    if 'minute' in events_df.columns:
        minute_dist = events_df['minute'].value_counts().sort_index()
        
        print(f"\nTemporal Distribution:")
        print(f"  Events per minute (mean): {len(events_df) / 90:.1f}")
        print(f"  Peak minute: {minute_dist.idxmax()} ({minute_dist.max()} events)")
        print(f"  Temporal variance: {events_df['minute'].var():.2f}")
    
    return {
        "event_type_stats": {
            "mean_frequency": np.mean(frequencies) if 'type' in events_df.columns else None,
            "frequency_std": np.std(frequencies) if 'type' in events_df.columns else None,
            "gini_coefficient": gini if 'type' in events_df.columns else None
        },
        "temporal_stats": {
            "mean_events_per_minute": len(events_df) / 90 if 'minute' in events_df.columns else None,
            "temporal_variance": events_df['minute'].var() if 'minute' in events_df.columns else None
        }
    }
# Example usage
competitions_df, summary = load_competitions(r"../../open-data")

# print("=== DATASET SCOPE (local copy) ===")
# for k, v in summary.items():
#     print(f"{k}: {v}")

# # Quick look at what fields you have
# print("\nColumns:", sorted(competitions_df.columns))
# print("\nSample rows:")
# print(competitions_df.head(3))


# analyze_competitions_hierarchy(competitions_df)

# analyze_360_coverage(competitions_df)

# analyze_data_structure("../../open-data")


events_df, events_summary = load_events(r"../../open-data", limit_files=5)
# for k, v in events_summary.items():
#     print(f"{k}: {v}")

# print("\nColumns:", sorted(events_df.columns))
# print("\nSample rows:")
print(events_df.head(30))

