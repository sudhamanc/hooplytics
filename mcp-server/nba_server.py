from mcp.server.fastmcp import FastMCP
import json
from pathlib import Path
import sys
import torch
import numpy as np

# Add project root (for the classification package) and this folder (for espn_client) to the path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).parent))

from classification.player_classifier_model import load_model, TierLabels
import espn_client as espn

# Initialize FastMCP server
mcp = FastMCP("nba-server")

# Global model and scaler
_model = None
_scaler_params = None
_feature_names = None


def _get_team_roster_data(team_name: str) -> dict:
    """
    Internal helper to get roster data without JSON serialization.
    Returns dict with team info and player list or error.
    """
    try:
        team = espn.find_team(team_name)
        if not team:
            return {"error": f"Team '{team_name}' not found."}
        players = espn.get_roster(team["id"])
        return {
            "team": team["full_name"],
            "season": espn.current_season_label(),
            "players": players,
            "player_count": len(players)
        }
    except Exception as e:
        return {"error": f"Error fetching team roster: {str(e)}"}


@mcp.tool()
def get_current_games_with_rosters() -> str:
    """
    COMPOSITE TOOL: Get today's games AND the complete rosters for all teams playing.
    
    This single tool provides everything needed to analyze today's matchups:
    - All live/scheduled games for today
    - Complete roster (player names) for each team in each game
    
    Returns:
        JSON string with games and their rosters. Format:
        {
          "games": [
            {
              "game_id": "...",
              "home_team": "Team Name",
              "away_team": "Team Name", 
              "home_roster": ["Player1", "Player2", ...],
              "away_roster": ["Player1", "Player2", ...],
              "status": "...",
              "home_score": X,
              "away_score": Y
            },
            ...
          ],
          "total_games": N
        }
    """
    try:
        games = espn.get_scoreboard()
        result = {"games": [], "total_games": 0}

        for game in games:
            home, away = game["homeTeam"], game["awayTeam"]

            def roster(side):
                try:
                    return espn.get_roster(side["id"]) if side.get("id") else []
                except Exception:
                    return []

            result["games"].append({
                "game_id": game["gameId"],
                "home_team": home.get("fullName", ""),
                "away_team": away.get("fullName", ""),
                "home_roster": roster(home),
                "away_roster": roster(away),
                "status": game["gameStatusText"],
                "home_score": home.get("score", 0),
                "away_score": away.get("score", 0)
            })

        result["total_games"] = len(result["games"])
        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Error fetching games with rosters: {str(e)}"}, indent=2)

@mcp.tool()
def get_live_games() -> str:
    """
    Get the current live games and scores for today.
    Returns a JSON string containing game details.
    """
    try:
        return json.dumps(espn.get_scoreboard(), indent=2)
    except Exception as e:
        return f"Error fetching live games: {str(e)}"

@mcp.tool()
def get_standings() -> str:
    """
    Get the current NBA standings for both conferences.
    Returns a JSON string containing standings.
    """
    try:
        return json.dumps(espn.get_standings(), indent=2)
    except Exception as e:
        return f"Error fetching standings: {str(e)}"

@mcp.tool()
def get_player_stats(player_name: str) -> str:
    """
    Get career statistics for a specific NBA player.
    Args:
        player_name: The full name of the player (e.g., "LeBron James")
    Returns:
        JSON string with player stats.
    """
    try:
        match = espn.search_player(player_name)
        if not match:
            return f"Player '{player_name}' not found."
        athlete_id, display_name = match

        career = espn.get_career_averages(athlete_id)
        if not career:
            return f"No career statistics found for {display_name}."

        stats = {
            "name": display_name,
            "seasons": career.get("seasons"),
            "first_season": career.get("first_season"),
            "last_season": career.get("last_season"),
            "games_played": career.get("gamesPlayed"),
            "minutes_per_game": career.get("avgMinutes"),
            "points_per_game": career.get("avgPoints"),
            "rebounds_per_game": career.get("avgRebounds"),
            "assists_per_game": career.get("avgAssists"),
            "steals_per_game": career.get("avgSteals"),
            "blocks_per_game": career.get("avgBlocks"),
            "field_goal_percentage": career.get("fieldGoalPct"),
            "three_point_percentage": career.get("threePointFieldGoalPct"),
            "free_throw_percentage": career.get("freeThrowPct"),
        }
        return json.dumps(stats, indent=2)
    except Exception as e:
        return f"Error fetching player stats: {str(e)}"


@mcp.tool()
def get_team_roster(team_name: str) -> str:
    """
    Get the current roster for an NBA team.
    Args:
        team_name: The team name or abbreviation (e.g., "Lakers", "LAL", "Los Angeles Lakers")
    Returns:
        JSON string with list of player names on the team.
    """
    result = _get_team_roster_data(team_name)
    if "error" in result:
        return result["error"]
    return json.dumps(result, indent=2)


def _load_classification_model():
    """Load the trained classification model and scaler parameters."""
    global _model, _scaler_params, _feature_names
    
    if _model is not None:
        return  # Already loaded
    
    try:
        model_dir = project_root / "data" / "models"
        model_path = model_dir / "player_classifier.pth"
        scaler_path = project_root / "data" / "scaler_params.json"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
        
        if not scaler_path.exists():
            raise FileNotFoundError(f"Scaler parameters not found at {scaler_path}.")
        
        # Load model
        _model = load_model(model_path, device='cpu')
        
        # Load scaler parameters
        with open(scaler_path, 'r') as f:
            _scaler_params = json.load(f)
            _feature_names = _scaler_params['feature_names']
        
    except Exception as e:
        raise RuntimeError(f"Failed to load classification model: {str(e)}")


def _normalize_features(features_dict):
    """Normalize features using saved scaler parameters."""
    global _scaler_params, _feature_names
    
    # Extract features in correct order
    features = []
    for feature_name in _feature_names:
        features.append(features_dict.get(feature_name, 0.0))
    
    # Convert to numpy array
    features_array = np.array([features])
    
    # Normalize using saved mean and scale
    mean = np.array(_scaler_params['mean'])
    scale = np.array(_scaler_params['scale'])
    
    normalized = (features_array - mean) / scale
    
    return normalized


def _classify(features_dict):
    """Run the classifier on one player's raw features. Returns (tier_id, probabilities)."""
    features = {name: float(features_dict.get(name, 0.0)) for name in _feature_names}
    normalized_features = _normalize_features(features)
    features_tensor = torch.FloatTensor(normalized_features)
    predicted_class, probabilities = _model.predict(features_tensor)
    return int(predicted_class[0]), probabilities


@mcp.tool()
def aggregate_roster_classifications(team_name: str) -> str:
    """
    AGGREGATOR TOOL: Classify all players on a team's roster and return tier counts + player lists.
    
    This tool provides a complete classification summary for an entire team roster:
    - Gets the team's current roster
    - Classifies each player into their performance tier from their 2025-26 season stats
    - Aggregates counts by tier (Elite, All-Star, Starter, Rotation, Bench)
    - Lists player names grouped by tier
    
    Use this tool when the user asks for:
    - "How many [tier] players does [team] have?"
    - "Give me tier counts for [team]"
    - "Classify all players on [team]"
    - "Show me the roster breakdown for [team]"
    
    Args:
        team_name: The team name or abbreviation (e.g., "Lakers", "Thunder", "OKC")
    
    Returns:
        JSON string with tier counts and player lists by tier.
    """
    try:
        _load_classification_model()

        roster_data = _get_team_roster_data(team_name)
        if "error" in roster_data:
            return json.dumps(roster_data)

        team_full_name = roster_data["team"]
        player_names = roster_data["players"]

        season_stats = espn.get_season_player_stats()

        tier_buckets = {"Elite": [], "All-Star": [], "Starter": [], "Rotation": [], "Bench": [], "Not Found": []}

        # Match roster names to season stats (exact normalized match only, to avoid
        # attributing one player's stats to another), then fetch +/- in parallel
        matched = []
        for player_name in player_names:
            row = season_stats.get(espn.normalize_name(player_name))
            if row is None:
                tier_buckets["Not Found"].append(player_name)
            else:
                matched.append((player_name, dict(row)))
        espn.add_plus_minus([row for _, row in matched])

        for player_name, row in matched:
            try:
                tier_id, _ = _classify(row)
                tier_buckets[TierLabels.get_tier_name(tier_id)].append(player_name)
            except Exception as e:
                tier_buckets["Not Found"].append(f"{player_name} (error: {str(e)})")

        result = {
            "team": team_full_name,
            "season": espn.STATS_SEASON_LABEL,
            "total_players": len(player_names),
            "tier_counts": {tier: len(tier_buckets[tier]) for tier in ["Elite", "All-Star", "Starter", "Rotation", "Bench"]},
            "players_by_tier": {tier: tier_buckets[tier] for tier in ["Elite", "All-Star", "Starter", "Rotation", "Bench"]}
        }

        if tier_buckets["Not Found"]:
            result["players_not_classified"] = tier_buckets["Not Found"]

        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps({"error": f"Aggregation failed: {str(e)}"})


@mcp.tool()
def classify_player_tier(player_name: str) -> str:
    """
    Classify an NBA player into a performance tier using a trained neural network.
    
    This tool uses a machine learning model trained on the last 5 complete seasons
    (2021-22 through 2025-26) to classify players from their 2025-26 season stats into
    one of five tiers, ranked against that season's league:
    - Elite (top 5%): Superstar players, MVP candidates
    - All-Star (80-95%): Top-tier players, all-star caliber
    - Starter (45-80%): Consistent starters with solid production
    - Rotation (20-45%): Regular contributors off the bench
    - Bench (bottom 20%, or under 15 games / 10 minutes per game): Limited role
    
    Args:
        player_name: The full name of the player (e.g., "Stephen Curry")
    
    Returns:
        JSON string with classification results including tier, confidence, and stats.
    """
    try:
        _load_classification_model()

        season_stats = espn.get_season_player_stats()
        player_data = espn.find_player_row(player_name, season_stats)

        if player_data is None:
            return (f"Player '{player_name}' not found in {espn.STATS_SEASON_LABEL} season data. "
                    "Please check the spelling or try a different player.")

        player_data = dict(player_data)
        espn.add_plus_minus([player_data])

        tier_id, probabilities = _classify(player_data)
        tier_name = TierLabels.get_tier_name(tier_id)

        probs = probabilities[0].numpy()
        confidence = float(probs[tier_id] * 100)

        # Return simplified text summary instead of complex JSON
        # This avoids Gemini content policy issues with detailed structured data
        return (
            f"{player_data['PLAYER_NAME']} ({player_data.get('TEAM_ABBREVIATION', 'N/A')}) "
            f"- Classified as {tier_name} tier ({confidence:.1f}% confidence) based on the "
            f"{espn.STATS_SEASON_LABEL} season. "
            f"Key stats: {player_data.get('PTS', 0):.1f} PPG, "
            f"{player_data.get('REB', 0):.1f} RPG, "
            f"{player_data.get('AST', 0):.1f} APG in {int(player_data.get('GP', 0))} games."
        )

    except FileNotFoundError as e:
        return f"Model not available: {str(e)}. Please run the training pipeline first."
    except Exception as e:
        return f"Classification failed: {str(e)}"

if __name__ == "__main__":
    # Run the server
    mcp.run()
