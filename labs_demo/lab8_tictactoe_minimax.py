"""Lab 8: tic-tac-toe with minimax and alpha-beta (node counts compared)."""

# Node counters for the comparison table
minimax_nodes = 0
alpha_beta_nodes = 0


def display_board(board):
    for row in (board[0:3], board[3:6], board[6:9]):
        print(" " + " | ".join(row))
    print()


def get_available_moves(board):
    return [i for i in range(9) if board[i] == ' ']


def check_winner(board):
    """Return 'X', 'O', 'Draw' or None."""
    winning_positions = [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6)
    ]
    for a, b, c in winning_positions:
        if board[a] != ' ' and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_terminal(board):
    return check_winner(board) is not None or len(get_available_moves(board)) == 0


def utility(board):
    """+1 if X wins, -1 if O wins, 0 for a draw."""
    winner = check_winner(board)
    if winner == 'X':
        return 1
    if winner == 'O':
        return -1
    return 0


def minimax(board, is_max):
    """Plain minimax value of a board."""
    global minimax_nodes
    minimax_nodes += 1

    if is_terminal(board):
        return utility(board)

    if is_max:
        best_score = float('-inf')
        for move in get_available_moves(board):
            board[move] = 'X'
            score = minimax(board, False)
            board[move] = ' '
            best_score = max(best_score, score)
        return best_score
    else:
        best_score = float('inf')
        for move in get_available_moves(board):
            board[move] = 'O'
            score = minimax(board, True)
            board[move] = ' '
            best_score = min(best_score, score)
        return best_score


def find_best_move(board):
    """Best move for X with plain minimax."""
    best_score = float('-inf')
    best_move = None
    for move in get_available_moves(board):
        board[move] = 'X'
        score = minimax(board, False)
        board[move] = ' '
        if score > best_score:
            best_score = score
            best_move = move
    return best_move, best_score


def alpha_beta(board, is_max, alpha, beta):
    """Minimax with alpha-beta pruning."""
    global alpha_beta_nodes
    alpha_beta_nodes += 1

    if is_terminal(board):
        return utility(board)

    if is_max:
        best_score = float('-inf')
        for move in get_available_moves(board):
            board[move] = 'X'
            score = alpha_beta(board, False, alpha, beta)
            board[move] = ' '
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
            if alpha >= beta:                       # MIN will never allow this branch
                break
        return best_score
    else:
        best_score = float('inf')
        for move in get_available_moves(board):
            board[move] = 'O'
            score = alpha_beta(board, True, alpha, beta)
            board[move] = ' '
            best_score = min(best_score, score)
            beta = min(beta, best_score)
            if beta <= alpha:                       # MAX will never allow this branch
                break
        return best_score


def find_best_move_alpha_beta(board):
    """Best move for X with alpha-beta."""
    best_score = float('-inf')
    best_move = None
    alpha = float('-inf')
    beta = float('inf')
    for move in get_available_moves(board):
        board[move] = 'X'
        score = alpha_beta(board, False, alpha, beta)
        board[move] = ' '
        if score > best_score:
            best_score = score
            best_move = move
        alpha = max(alpha, best_score)
    return best_move, best_score


test_boards = {
    "Lab test board": [
        'X', 'O', 'X',
        'O', 'X', ' ',
        ' ', ' ', 'O'
    ],
    "X must block": [
        'O', 'O', ' ',
        'X', ' ', ' ',
        'X', ' ', ' '
    ],
    "Empty board": [' '] * 9,
}


def compare_all(boards=test_boards, show=True):
    """Run both algorithms on the same boards and return the comparison rows."""
    global minimax_nodes, alpha_beta_nodes
    rows = []
    for name, board in boards.items():
        board = list(board)
        if show:
            print(name)
            display_board(board)

        minimax_nodes = 0
        mm_move, mm_value = find_best_move(board)
        mm_count = minimax_nodes

        alpha_beta_nodes = 0
        ab_move, ab_value = find_best_move_alpha_beta(board)
        ab_count = alpha_beta_nodes

        rows.append((name, mm_move, mm_value, mm_count, ab_move, ab_value, ab_count))

    if show:
        print(f"{'Board':16s} | {'Minimax move':12s} | {'value':5s} | {'nodes':6s} | "
              f"{'Alpha-Beta move':15s} | {'value':5s} | {'nodes':6s}")
        print("-" * 86)
        for name, mm_move, mm_value, mm_count, ab_move, ab_value, ab_count in rows:
            print(f"{name:16s} | {str(mm_move):12s} | {mm_value:5d} | {mm_count:6d} | "
                  f"{str(ab_move):15s} | {ab_value:5d} | {ab_count:6d}")
    return rows


def main():
    compare_all()


if __name__ == "__main__":
    main()
