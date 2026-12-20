"""The lab-style demo scripts must keep agreeing with the project code they mirror."""
from labs_demo import lab3_bst_and_graph_search as lab3
from labs_demo import lab4_match_stats_functional as lab4
from labs_demo import lab7_map_coloring_csp as lab7
from labs_demo import lab8_tictactoe_minimax as lab8


def test_lab3_bst_sorted_and_bfs_matches_project(capsys):
    ordered, bfs_order, dfs_order, project_path = lab3.main()
    assert ordered == sorted(set(ordered))
    assert bfs_order[-1] == (lab3.lane_problem().H, project_path[-1])
    assert dfs_order[-1][0] == lab3.lane_problem().H


def test_lab4_summary_on_small_log():
    matches = [
        dict(kind_a="ai", kind_b="human", result="WIN_A", score_a="10", score_b="4"),
        dict(kind_a="human", kind_b="ai", result="WIN_A", score_a="9", score_b="7"),
        dict(kind_a="ai", kind_b="bot", result="DRAW", score_a="5", score_b="5"),
        dict(kind_a="human", kind_b="bot", result="WIN_B", score_a="1", score_b="2"),
    ]
    s = lab4.summarise(matches)
    assert s["ai_matches"] == 3
    assert abs(s["ai_win_rate"] - 1.5 / 3) < 1e-12
    assert abs(s["mean_margin"] - (6 - 2 + 0) / 3) < 1e-12
    assert s["opponents"] == ["bot", "human"]


def test_lab7_project_csp_agrees_with_lab(capsys):
    lab_solution, project_solution = lab7.main()
    assert lab_solution == project_solution == {"A": "Red", "B": "Green", "C": "Blue"}


def test_lab8_alpha_beta_same_move_fewer_nodes():
    boards = {k: v for k, v in lab8.test_boards.items() if k != "Empty board"}
    for name, mm_move, mm_value, mm_nodes, ab_move, ab_value, ab_nodes in lab8.compare_all(boards, show=False):
        assert (mm_move, mm_value) == (ab_move, ab_value), name
        assert ab_nodes <= mm_nodes, name
    assert lab8.find_best_move(list(lab8.test_boards["Lab test board"]))[0] == 6
