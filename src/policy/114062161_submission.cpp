#include <utility>
#include <algorithm>
#include "114062161_state.hpp"
#include "114062161_submission.hpp"

/*============================================================
 * Quiescence — eval_ctx ==> Using the exact same PVS' eval_ctx
 *
 * Negamax with pruning. Caller manages memory.
 *============================================================*/
int Submission::eval_ctx(
    State *state,
    int depth,
    int alpha, int beta,
    GameHistory &history,
    int ply,
    SearchContext &ctx,
    const SubmissionParams &p)
{
    ctx.nodes++;
    if (ply > ctx.seldepth)
    {
        ctx.seldepth = ply;
    }
    if (ctx.stop)
    {
        return 0;
    }

    /* === Lazy move generation (sets game_state) === */
    if (state->legal_actions.empty() && state->game_state == UNKNOWN)
    {
        state->get_legal_actions();
    }

    // Change the order of legal_actions according to (Most Valuable Victim - Least Valuable Attacker)
    // It will improve the performance of PVS & QS loop because PVS always assume that
    // the first move is the best move
    /* === MVV-LVA Move Ordering ===*/
    std::stable_sort(state->legal_actions.begin(), state->legal_actions.end(), [&state](const Move &a, const Move &b)
                     {
        int dest_row_A = a.second.first;
        // Promotion: pion reaching row 0 or row BOARD_H-1
        int piece_A = state->piece_at(state->player, a.first.first, a.first.second);
        bool promote_A = (piece_A == 1 && (dest_row_A == 0 || dest_row_A == BOARD_H-1));

        int attacker_A = piece_A;
        int victim_A = state->piece_at(1-state->player, dest_row_A, a.second.second);
        int score_A = (victim_A>0) ? (victim_A*10) - attacker_A: 0;
        // We need to do *10 so taht any capture moves will be better than any non-capture moves

        if (promote_A) score_A += 1000;

        int dest_row_B = b.second.first;
        int piece_B = state->piece_at(state->player, b.first.first, b.first.second);
        bool promote_B = (piece_B == 1 && (dest_row_B == 0 || dest_row_B == BOARD_H-1));

        int attacker_B = piece_B;
        int victim_B = state->piece_at(1-state->player, dest_row_B, b.second.second);
        int score_B = (victim_B>0) ? (victim_B*10) - attacker_B: 0;
        // We need to do *10 so taht any capture moves will be better than any non-capture moves

        if (promote_B) score_B += 1000;

        return score_A > score_B; });

    /* === Terminal / leaf checks === */

    // return the score for a winning terminal state
    // Hint: prefer faster wins by using ply.
    if (state->game_state == WIN)
    {
        return P_MAX - ply;
    }

    if (state->game_state == DRAW)
    {
        return 0;
    }

    /* === Repetition check (game-specific) === */
    int rep_score;
    if (state->check_repetition(history, rep_score))
    {
        return rep_score;
    }
    history.push(state->hash());

    // Use quiescence_search instead of normal evaluate()
    if (depth <= 0)
    {
        int score = quiescence_search(state, alpha, beta, history, ply, ctx, p);
        history.pop(state->hash());
        return score;
    }

    /* === PVS Negamax loop === */
    int best_score = M_MAX;
    bool first_move = true;

    for (auto &action : state->legal_actions)
    {
        // create the child state after applying action
        State *next = state->next_state(action);

        bool same = next->same_player_as_parent();

        int child;
        if (first_move)
        {
            if (same)
                child = eval_ctx(next, depth - 1, alpha, beta, history, ply + 1, ctx, p);

            else
                child = eval_ctx(next, depth - 1, -beta, -alpha, history, ply + 1, ctx, p);

            first_move = false;
        }

        else
        {
            if (same)
                child = eval_ctx(next, depth - 1, alpha, alpha + 1, history, ply + 1, ctx, p);

            else
                child = eval_ctx(next, depth - 1, -(alpha + 1), -alpha, history, ply + 1, ctx, p);

            int temp_score = same ? child : -child;

            if (temp_score > alpha && temp_score < beta)
            {
                if (same)
                    child = eval_ctx(next, depth - 1, alpha, beta, history, ply + 1, ctx, p);

                else
                    child = eval_ctx(next, depth - 1, -beta, -alpha, history, ply + 1, ctx, p);
            }
        }

        int score = same ? child : -child;

        delete next;

        // [ Hackathon ]
        // update best_score if this child is better.
        if (score > best_score)
            best_score = score;

        // update alpha if current score is better than previous alpha
        if (score > alpha)
            alpha = score;

        // Pruning : if alpha >= beta, of course we want to choose that alpha,
        // but opponent won't ever choose that new alpha since it's bigger than beta
        if (alpha >= beta)
            break;
    }

    history.pop(state->hash());
    return best_score;
}

/*============================================================
 * Quiescence — quiescence_search ==> The real implementation of quiescence algorithm
 *============================================================*/
int Submission::quiescence_search(
    State *state,
    int alpha, int beta,
    GameHistory &history,
    int ply,
    SearchContext &ctx,
    const SubmissionParams &p)
{
    ctx.nodes++;
    if (ply > ctx.seldepth)
        ctx.seldepth = ply;
    if (ctx.stop)
        return 0;

    /* === Terminal / leaf checks === */

    // return the score for a winning terminal state
    // Hint: prefer faster wins by using ply.
    if (state->game_state == WIN)
        return P_MAX - ply;

    if (state->game_state == DRAW)
        return 0;

    int stand_pat = state->evaluate(p.use_kp_eval, p.use_eval_mobility, &history);

    if (ply >= 50) return stand_pat;

    if (stand_pat >= beta)
        return beta;

    int best_score = stand_pat;

    if (stand_pat > alpha)
        alpha = stand_pat;

    /* === Lazy move generation (sets game_state) === */
    if (state->legal_actions.empty() && state->game_state == UNKNOWN)
    {
        state->get_legal_actions();
    }

    // Change the order of legal_actions according to (Most Valuable Victim - Least Valuable Attacker)
    // It will improve the performance of PVS & QS loop because PVS always assume that
    // the first move is the best move
    /* === MVV-LVA Move Ordering ===*/
    std::stable_sort(state->legal_actions.begin(), state->legal_actions.end(), [&state](const Move &a, const Move &b)
                     {
        int dest_row_A = a.second.first;
        int piece_A = state->piece_at(state->player, a.first.first, a.first.second);
        bool promote_A = (piece_A == 1 && (dest_row_A == 0 || dest_row_A == BOARD_H-1));

        int attacker_A = piece_A;
        int victim_A = state->piece_at(1-state->player, dest_row_A, a.second.second);
        int score_A = (victim_A>0) ? (victim_A*10) - attacker_A: 0;
        // We need to do *10 so taht any capture moves will be better than any non-capture moves

        if (promote_A) score_A += 1000;

        int dest_row_B = b.second.first;
        int piece_B = state->piece_at(state->player, b.first.first, b.first.second);
        bool promote_B = (piece_B == 1 && (dest_row_B == 0 || dest_row_B == BOARD_H-1));

        int attacker_B = piece_B;
        int victim_B = state->piece_at(1-state->player, dest_row_B, b.second.second);
        int score_B = (victim_B>0) ? (victim_B*10) - attacker_B: 0;
        // We need to do *10 so taht any capture moves will be better than any non-capture moves

        if (promote_B) score_B += 1000;

        return score_A > score_B; });

    for (auto &action : state->legal_actions)
    {
        int dest_row = action.second.first;
        int piece = state->piece_at(state->player, action.first.first, action.first.second);
        bool is_promote = (piece == 1 && (dest_row == 0 || dest_row == BOARD_H - 1));
        bool is_capture = (state->piece_at(1 - state->player, dest_row, action.second.second) != 0);

        if (!is_promote && !is_capture)
            continue;

        State *next = state->next_state(action);

        bool same = next->same_player_as_parent();

        int child;
        if (same)
        {
            child = quiescence_search(next, alpha, beta, history, ply + 1, ctx, p);
        }
        else
        {
            child = quiescence_search(next, -beta, -alpha, history, ply + 1, ctx, p);
        }

        int score = same ? child : -child;
        delete next;

        if (score > best_score)
            best_score = score;

        if (score > alpha)
            alpha = score;

        if (alpha >= beta)
            break;
    }
    return best_score;
}

/*============================================================
 * Quiescence — search ==> Using the exact same PVS' search
 *
 * Iterate legal moves, call eval_ctx, return SearchResult.
 *============================================================*/
SearchResult Submission::search(
    State *state,
    int depth,
    GameHistory &history,
    SearchContext &ctx)
{
    ctx.reset();
    SubmissionParams p = SubmissionParams::from_map(ctx.params);

    SearchResult best_result;
    best_result.depth = depth;

    if (!state->legal_actions.size())
        state->get_legal_actions();

    // Change the order of legal_actions according to (Most Valuable Victim - Least Valuable Attacker)
    // It will improve the performance of PVS & QS loop because PVS always assume that
    // the first move is the best move
    /* === MVV-LVA Move Ordering ===*/
    std::stable_sort(state->legal_actions.begin(), state->legal_actions.end(), [&state](const Move &a, const Move &b)
                     {
        int dest_row_A = a.second.first;
        int piece_A = state->piece_at(state->player, a.first.first, a.first.second);
        bool promote_A = (piece_A == 1 && (dest_row_A == 0 || dest_row_A == BOARD_H-1));

        int attacker_A = piece_A;
        int victim_A = state->piece_at(1-state->player, dest_row_A, a.second.second);
        int score_A = (victim_A>0) ? (victim_A*10) - attacker_A: 0;
        // We need to do *10 so taht any capture moves will be better than any non-capture moves

        if (promote_A) score_A += 1000;

        int dest_row_B = b.second.first;
        int piece_B = state->piece_at(state->player, b.first.first, b.first.second);
        bool promote_B = (piece_B == 1 && (dest_row_B == 0 || dest_row_B == BOARD_H-1));

        int attacker_B = piece_B;
        int victim_B = state->piece_at(1-state->player, dest_row_B, b.second.second);
        int score_B = (victim_B>0) ? (victim_B*10) - attacker_B: 0;
        // We need to do *10 so taht any capture moves will be better than any non-capture moves

        if (promote_B) score_B += 1000;

        return score_A > score_B; });

    // We will store result of each depth on temp_result and update if it's better than the previous result
    for (int d = 1; d <= depth; d++)
    {
        // in case we've run out of time but haven't finish go through all the depth
        SearchResult temp_result;
        temp_result.depth = d;

        if (d > 1 && best_result.pv.size() > 0)
        {
            auto it = std::find(state->legal_actions.begin(), state->legal_actions.end(), best_result.best_move);
            if (it != state->legal_actions.end())
                std::rotate(state->legal_actions.begin(), it, it + 1);
        }

        // The rest are the same

        int best_score = M_MAX - 10;

        int alpha = M_MAX;
        int beta = P_MAX;

        int move_index = 0;
        int total_moves = (int)state->legal_actions.size();

        bool first_move = true;

        for (auto &action : state->legal_actions)
        {
            /* search this move starting from the root */
            State *next = state->next_state(action);

            bool same = next->same_player_as_parent();

            int child;
            if (first_move)
            {
                if (same)
                    child = eval_ctx(next, d - 1, alpha, beta, history, 1, ctx, p);

                else
                    child = eval_ctx(next, d - 1, -beta, -alpha, history, 1, ctx, p);

                first_move = false;
            }

            else
            {
                if (same)
                    child = eval_ctx(next, d - 1, alpha, alpha + 1, history, 1, ctx, p);

                else
                    child = eval_ctx(next, d - 1, -(alpha + 1), -alpha, history, 1, ctx, p);

                int temp_score = same ? child : -child;

                if (temp_score > alpha && temp_score < beta)
                {
                    if (same)
                        child = eval_ctx(next, d - 1, alpha, beta, history, 1, ctx, p);

                    else
                        child = eval_ctx(next, d - 1, -beta, -alpha, history, 1, ctx, p);
                }
            }

            int score = same ? child : -child;

            delete next;

            if (ctx.stop)
                break;

            if (score > best_score)
            {
                // keep this move if it is the best so far
                best_score = score;

                // update alpha if current score is better than previous alpha
                if (best_score > alpha)
                    alpha = best_score;

                temp_result.best_move = action;
                temp_result.pv = {action};
                temp_result.score = best_score;

                if (p.report_partial && ctx.on_root_update)
                {
                    ctx.on_root_update({temp_result.best_move, best_score, d, move_index + 1, total_moves});
                }
            }
            move_index++;
        }

        if (ctx.stop)
            break;

        best_result = temp_result;
    }

    // [ Hackathon ]
    // update result and return
    best_result.nodes = ctx.nodes;
    best_result.seldepth = ctx.seldepth;
    return best_result;
}

/*============================================================
 * Quiescence — default_params / param_defs
 *============================================================*/
ParamMap Submission::default_params()
{
    return {
        {"UseKPEval", "true"},
        {"UseEvalMobility", "true"},
        {"ReportPartial", "true"},
    };
}

std::vector<ParamDef> Submission::param_defs()
{
    return {
        {"UseKPEval", ParamDef::CHECK, "true"},
        {"UseEvalMobility", ParamDef::CHECK, "true"},
        {"ReportPartial", ParamDef::CHECK, "true"},
    };
}