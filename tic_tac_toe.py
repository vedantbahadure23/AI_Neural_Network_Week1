"""AI Tic-Tac-Toe: Minimax AI + Pandas game-history cleaning."""
import csv
import os
import random
from datetime import datetime

try:
    import pandas as pd
except ImportError:
    pd = None

EMPTY, HUMAN, AI = " ", "X", "O"
RAW_LOG = "data/game_history_raw.csv"
CLEAN_LOG = "outputs/game_history_clean.csv"
SUMMARY_LOG = "outputs/game_summary_for_powerbi.csv"

def print_board(board):
    print()
    for row in range(3):
        vals = [board[row*3+c] if board[row*3+c] != EMPTY else str(row*3+c+1) for c in range(3)]
        print(" " + " | ".join(vals))
        if row < 2: print("---+---+---")
    print()

def check_winner(board, player):
    lines = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
    return any(all(board[i] == player for i in line) for line in lines)

def available_moves(board):
    return [i for i, cell in enumerate(board) if cell == EMPTY]

def is_draw(board):
    return EMPTY not in board and not check_winner(board, HUMAN) and not check_winner(board, AI)

def minimax(board, depth, maximizing):
    if check_winner(board, AI): return 10 - depth
    if check_winner(board, HUMAN): return depth - 10
    if EMPTY not in board: return 0
    if maximizing:
        best = float("-inf")
        for move in available_moves(board):
            board[move] = AI
            score = minimax(board, depth+1, False)
            board[move] = EMPTY
            best = max(best, score)
        return best
    best = float("inf")
    for move in available_moves(board):
        board[move] = HUMAN
        score = minimax(board, depth+1, True)
        board[move] = EMPTY
        best = min(best, score)
    return best

def best_ai_move(board):
    best_score, best_move = float("-inf"), None
    for move in available_moves(board):
        board[move] = AI
        score = minimax(board, 0, False)
        board[move] = EMPTY
        if score > best_score:
            best_score, best_move = score, move
    return best_move

def ensure_dirs():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

def save_record(record):
    ensure_dirs()
    exists = os.path.exists(RAW_LOG) and os.path.getsize(RAW_LOG) > 0
    fields = ["game_id","played_at","human_symbol","ai_symbol","human_moves","ai_moves","result","move_count","duration_seconds"]
    with open(RAW_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if not exists: writer.writeheader()
        writer.writerow(record)

def clean_and_export_data():
    """Pandas cleaning: deduplicate, normalize text, convert numeric columns, filter invalid rows."""
    ensure_dirs()
    if pd is None:
        print("Pandas missing. Run: python -m pip install -r requirements.txt")
        return
    if not os.path.exists(RAW_LOG) or os.path.getsize(RAW_LOG) == 0:
        print("No game records yet. Play a completed game first.")
        return
    df = pd.read_csv(RAW_LOG).drop_duplicates()
    for col in ["game_id","played_at","human_symbol","ai_symbol","result"]:
        df[col] = df[col].fillna("").astype(str).str.strip()
    for col in ["move_count","duration_seconds"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["move_count","duration_seconds"])
    df = df[df["result"].isin(["Human Win","AI Win","Draw"])]
    df = df[df["game_id"] != ""]
    for col in ["human_moves","ai_moves"]:
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["move_count"] = df["move_count"].astype(int)
    df["duration_seconds"] = df["duration_seconds"].round(2)
    df.to_csv(CLEAN_LOG, index=False)
    summary = df.groupby("result").agg(
        games=("game_id","count"),
        average_moves=("move_count","mean"),
        average_duration_seconds=("duration_seconds","mean")
    ).reset_index()
    summary[["average_moves","average_duration_seconds"]] = summary[["average_moves","average_duration_seconds"]].round(2)
    summary.to_csv(SUMMARY_LOG, index=False)
    print(f"Cleaned dataset saved: {CLEAN_LOG}")
    print(f"Power BI summary saved: {SUMMARY_LOG}")
    print(f"Clean records: {len(df)}")

def play_game():
    board, human_moves, ai_moves = [EMPTY]*9, [], []
    game_id = datetime.now().strftime("%Y%m%d%H%M%S") + str(random.randint(100,999))
    started = datetime.now()
    print("You are X; AI is O. Choose squares 1 to 9.")
    print_board(board)
    while True:
        try: raw = input("Square (1-9), or q to cancel: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled."); return
        if raw == "q":
            print("Unfinished game not saved."); return
        if not raw.isdigit() or not 1 <= int(raw) <= 9:
            print("Enter a number from 1 to 9."); continue
        move = int(raw)-1
        if board[move] != EMPTY:
            print("That square is occupied."); continue
        board[move] = HUMAN
        human_moves.append(move+1)
        print_board(board)
        if check_winner(board, HUMAN):
            result = "Human Win"; print("You win!"); break
        if is_draw(board):
            result = "Draw"; print("Draw!"); break
        move = best_ai_move(board)
        board[move] = AI
        ai_moves.append(move+1)
        print(f"AI chooses square {move+1}.")
        print_board(board)
        if check_winner(board, AI):
            result = "AI Win"; print("AI wins!"); break
        if is_draw(board):
            result = "Draw"; print("Draw!"); break
    record = {
        "game_id":game_id, "played_at":started.isoformat(timespec="seconds"),
        "human_symbol":HUMAN, "ai_symbol":AI,
        "human_moves":" ".join(map(str,human_moves)), "ai_moves":" ".join(map(str,ai_moves)),
        "result":result, "move_count":len(human_moves)+len(ai_moves),
        "duration_seconds":round((datetime.now()-started).total_seconds(),2)
    }
    save_record(record)
    print(f"Saved game result: {result}")
    clean_and_export_data()

def main():
    ensure_dirs()
    while True:
        print("\\n===== MAIN MENU =====\\n1. Play against AI\\n2. Clean data for Power BI\\n3. Exit")
        choice = input("Choose (1-3): ").strip()
        if choice == "1": play_game()
        elif choice == "2": clean_and_export_data()
        elif choice == "3":
            print("Thanks for playing!"); break
        else: print("Choose 1, 2, or 3.")

if __name__ == "__main__":
    main()
