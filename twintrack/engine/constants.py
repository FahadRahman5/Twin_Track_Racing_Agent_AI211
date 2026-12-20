"""Fixed numbers of the DLD board: 8x8 road, 15 Hz clock, 112 timer ticks."""

LANES = 8
ROWS = 8                # row 0 is the top of the road, row 7 is where the car sits
JUDGE_ROW = 6           # a crash is decided as row 6 moves down into the car's row
START_LANE = 3
START_LIVES = 3

MCLK_HZ = 15
SPEED_DIVS = (16, 8, 4, 2)
TIMER_DIV = 16
TIMER_TICKS = 112
WARN_FROM = 96
MCLK_PER_MATCH = TIMER_TICKS * TIMER_DIV

FSM_IDLE, FSM_RACE, FSM_OVER = "IDLE", "RACE", "OVER"
RESULT_WIN_A, RESULT_WIN_B, RESULT_DRAW = "WIN_A", "WIN_B", "DRAW"
