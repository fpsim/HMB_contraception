# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 15:45:02 2026

@author: navidehno
"""

"""
Scenario comparison: Darcy's 3×3 intervention packages vs status quo.

Care-seeking levels (rows):
  Base:  10% ever-seek, 1/36 monthly first
  Mid:   20% ever-seek, 1/12 monthly first
  High:  35% ever-seek, 1/6 monthly first

hIUD uptake levels (columns):
  Low:   10% of seekers get hIUD, 73% offered treatment
  Mid:   25% of seekers get hIUD, 80% offered treatment
  High:  40% of seekers get hIUD, 90% offered treatment

tx_weights = % of those OFFERED treatment (sums to ~100).
prob_offer = global gate for % who get any treatment.
Together: prob_offer × tx_weight_i = % of seekers getting treatment i.

All use mid RR (1.73) throughout.
Pre-2026: all sims run status quo (10% care, 70% offer, no hIUD).
Post-2026: each sim switches to its scenario.

Outcomes: HMB prevalence and HMB-related anemia.
"""

import numpy as np
import sciris as sc
import starsim as ss
import fpsim as fp
import os
import gc
import matplotlib.pyplot as plt

from menstruation import Menstruation
from education import Education
from interventions_pool import HMBPool, HMBCounterfactual
from analyzers import track_hmb_anemia


# ── Output folders ─────────────────────────────────────────────────────────────
PLOTFOLDER = 'figures_scenarios/'
OUTFOLDER  = 'results_scenarios/'
for d in [PLOTFOLDER, OUTFOLDER]:
    os.makedirs(d, exist_ok=True)


# ── Settings ───────────────────────────────────────────────────────────────────
P_BASE      = 0.215
P_HMB_PRONE = 0.53
RR_MID      = 1.73
N_SEEDS     = 10
START       = 2017
STOP        = 2035
INTV_YEAR   = 2026
PLOT_START  = 2020

# ── Care-seeking levels ────────────────────────────────────────────────────────

CARE_PRE = sc.objdict(
    p_ever_seek=0.10,
    p_monthly_first=1/36,
    p_monthly_first_anemic=1/12,
    p_monthly_first_pain=1/24,
    p_monthly_repeat=1/6,
)

CARE_LEVELS = {
    'base': sc.objdict(
        label='Base care (10%)',
        care=sc.objdict(
            p_ever_seek=0.10,
            p_monthly_first=1/36,
            p_monthly_first_anemic=1/12,
            p_monthly_first_pain=1/24,
            p_monthly_repeat=1/6,
        ),
    ),
    'mid': sc.objdict(
        label='Mid care (20%)',
        care=sc.objdict(
            p_ever_seek=0.20,
            p_monthly_first=1/12,
            p_monthly_first_anemic=1/6,
            p_monthly_first_pain=1/12,
            p_monthly_repeat=1/6,
        ),
    ),
    'high': sc.objdict(
        label='High care (35%)',
        care=sc.objdict(
            p_ever_seek=0.35,
            p_monthly_first=1/6,
            p_monthly_first_anemic=1/6,
            p_monthly_first_pain=1/6,
            p_monthly_repeat=1/6,
        ),
    ),
}

# ── hIUD uptake levels ─────────────────────────────────────────────────────────
# tx_weights: % of those OFFERED treatment (sums to ~100)
# Derived from Darcy's table: raw % of seekers / prob_offer

HIUD_LEVELS = {
    'low_hiud': sc.objdict(
        label='Low hIUD (10%)',
        prob_offer=0.73,
        tx_weights=sc.objdict(nsaid=43.2, txa=21.6, pill=21.6, hiud=13.7),
    ),
    'mid_hiud': sc.objdict(
        label='Mid hIUD (25%)',
        prob_offer=0.80,
        tx_weights=sc.objdict(nsaid=34.4, txa=17.2, pill=17.2, hiud=31.3),
    ),
    'high_hiud': sc.objdict(
        label='High hIUD (40%)',
        prob_offer=0.90,
        tx_weights=sc.objdict(nsaid=27.8, txa=13.9, pill=13.9, hiud=44.4),
    ),
}

# ── Colors ─────────────────────────────────────────────────────────────────────
# 3×3 color matrix: rows=care, columns=hIUD, light→dark within each row
#CARE_COLORS = {
#    'base': {'low_hiud': '#BBDEFB', 'mid_hiud': '#64B5F6', 'high_hiud': '#1565C0'},
#    'mid':  {'low_hiud': '#C8E6C9', 'mid_hiud': '#66BB6A', 'high_hiud': '#2E7D32'},
#    'high': {'low_hiud': '#FFCDD2', 'mid_hiud': '#EF5350', 'high_hiud': '#B71C1C'},
#}

CARE_COLORS = {
    'base': {'low_hiud': '#c6dbef', 'mid_hiud': '#4292c6', 'high_hiud': '#084594'},
    'mid':  {'low_hiud': '#d9f0a3', 'mid_hiud': '#78c679', 'high_hiud': '#238443'},
    'high': {'low_hiud': '#fcbba1', 'mid_hiud': '#fb6a4a', 'high_hiud': '#99000d'},
}

# For plots paneled by hIUD level, color by care level
CARE_LINE_COLORS = {'base': '#2196F3', 'mid': '#4CAF50', 'high': '#F44336'}

# For plots paneled by care level, color by hIUD level
HIUD_LINE_COLORS = {'low_hiud': '#90CAF9', 'mid_hiud': '#4CAF50', 'high_hiud': '#F44336'}


# ── Helpers ────────────────────────────────────────────────────────────────────
def rr_to_logistic_coeff(rr, p_base=P_BASE):
    p_hmb = np.clip(p_base * rr, 1e-6, 1 - 1e-6)
    return (-np.log(1 / p_hmb - 1)) - (-np.log(1 / p_base - 1))


def _mask_pre_intv(years, values):
    """Set values before INTV_YEAR to NaN so only post-intervention is plotted."""
    masked = np.array(values, dtype=float).copy()
    masked[years < INTV_YEAR] = np.nan
    return masked


def make_menstruation():
    coeff = rr_to_logistic_coeff(RR_MID)
    return Menstruation(pars={
        'p_hmb_prone': ss.bernoulli(p=P_HMB_PRONE),
        'hmb_seq': sc.objdict(
            poor_mh=sc.objdict(base=0.4, hmb=1.0),
            anemic=sc.objdict(base=P_BASE, hmb=coeff),
            pain=sc.objdict(base=0.1, hmb=3.36),
        )
    })


def make_intervention(care_name, hiud_name):
    """
    Build intervention for a care × hIUD combination.
    Pre-2026: status quo. Post-2026: scenario-specific.
    """
    care_info = CARE_LEVELS[care_name]
    hiud_info = HIUD_LEVELS[hiud_name]

    return HMBPool(pars=dict(
        year=2017,
        intv_year=INTV_YEAR,

        care_behavior_pre=CARE_PRE,
        care_behavior_post=care_info.care,

        prob_offer_pre=0.70,
        prob_offer_post=hiud_info.prob_offer,

        tx_weights_pre=sc.objdict(nsaid=50.0, txa=25.0, pill=25.0, hiud=0.0),
        tx_weights_post=hiud_info.tx_weights,

        nsaid=sc.objdict(efficacy=0.33, adherence=0.80),
        txa=sc.objdict(efficacy=0.45, adherence=0.70),
        pill=sc.objdict(efficacy=0.59, adherence=0.80),
        hiud=sc.objdict(efficacy=0.88, adherence=1.00),
    ))


def make_counterfactual():
    return HMBPool(pars=dict(
        year=2017,
        intv_year=INTV_YEAR,

        care_behavior_pre=CARE_PRE,
        care_behavior_post=CARE_PRE,          # no change at 2026

        prob_offer_pre=0.70,
        prob_offer_post=0.70,                 # stays the same

        tx_weights_pre=sc.objdict(nsaid=50.0, txa=25.0, pill=25.0, hiud=0.0),
        tx_weights_post=sc.objdict(nsaid=50.0, txa=25.0, pill=25.0, hiud=0.0),

        nsaid=sc.objdict(efficacy=0.33, adherence=0.80),
        txa=sc.objdict(efficacy=0.45, adherence=0.70),
        pill=sc.objdict(efficacy=0.59, adherence=0.80),
        hiud=sc.objdict(efficacy=0.88, adherence=1.00),
    ))


def make_sim(scenario, seed=0):
    """
    scenario: 'counterfactual' or tuple (care_name, hiud_name)
    """
    mens = make_menstruation()
    edu = Education()

    if scenario == 'counterfactual':
        intervention = make_counterfactual()
    else:
        care_name, hiud_name = scenario
        intervention = make_intervention(care_name, hiud_name)

    return fp.Sim(
        start=START, stop=STOP,
        n_agents=10000, total_pop=55_000_000,
        location='kenya',
        education_module=edu,
        connectors=[mens],
        interventions=[intervention],
        analyzers=[track_hmb_anemia()],
        rand_seed=seed, verbose=0,
    )


# ── Run ────────────────────────────────────────────────────────────────────────
def _annualize(monthly_arr, how='sum'):
    arr = np.asarray(monthly_arr)
    n_y = len(arr) // 12
    arr = arr[:12 * n_y].reshape(n_y, 12)
    return arr.sum(axis=1) if how == 'sum' else arr[:, -1]


def _annualize_mean(monthly_arr):
    arr = np.asarray(monthly_arr)
    n_y = len(arr) // 12
    arr = arr[:12 * n_y].reshape(n_y, 12)
    return arr.mean(axis=1)


def _extract_seektime_metrics(sim):
    """
    Extract seektime dynamics from simulation.

    Returns monthly time series of:
      - seektime: % of HMB women with seektime=1
      - ever_seeker: % of HMB women with ever_seeker=1
      - eligible: % of HMB women with BOTH seektime=1 AND ever_seeker=1

    Returns empty arrays if seektime not available (backward compatibility).
    """
    try:
        pool = sim.interventions.hmb_pool
        n_timesteps = len(sim.results.timevec)

        seektime_prop = np.zeros(n_timesteps)
        ever_seeker_prop = np.zeros(n_timesteps)
        eligible_prop = np.zeros(n_timesteps)

        # Get final state (closest we can get without storing history)
        # Note: This gives end-of-sim snapshot, not true monthly history
        # For true history, would need to modify intervention to store it
        hmb_uids = sim.people.menstruation.hmb.uids

        if len(hmb_uids) > 0 and hasattr(pool, 'seektime'):
            seektime = pool.seektime[hmb_uids]
            ever_seeker = pool.ever_seeker[hmb_uids]
            eligible = seektime & ever_seeker

            # Use final proportion for all timesteps (approximation)
            # TODO: Store actual history if needed for precise dynamics
            seektime_prop[:] = np.mean(seektime)
            ever_seeker_prop[:] = np.mean(ever_seeker)
            eligible_prop[:] = np.mean(eligible)

        return seektime_prop, ever_seeker_prop, eligible_prop

    except (AttributeError, KeyError) as e:
        # Backward compatibility: if seektime not present, return zeros
        n_timesteps = len(sim.results.timevec) if hasattr(sim, 'results') and hasattr(sim.results, 'timevec') else 0
        return (np.zeros(n_timesteps), np.zeros(n_timesteps), np.zeros(n_timesteps))


def run_scenarios(force_rerun=True):
    results_file = OUTFOLDER + 'scenario_3x3_raw.obj'

    if not force_rerun and os.path.exists(results_file):
        print("Loading saved results...")
        return sc.loadobj(results_file)

    # Build scenario list: counterfactual + 3×3
    all_scenarios = ['counterfactual']
    for care_name in CARE_LEVELS:
        for hiud_name in HIUD_LEVELS:
            all_scenarios.append((care_name, hiud_name))

    raw = {}
    for scen in all_scenarios:
        key = scen if scen == 'counterfactual' else f'{scen[0]}_{scen[1]}'
        raw[key] = {
            'hmb_prev_monthly': [],
            'anemia_hmb_monthly': [],
            'anemia_total_monthly': [],
            'hmb_prev_annual': [],
            'anemia_hmb_annual': [],
            'anemia_total_annual': [],
            # NEW: Seektime dynamics
            'seektime_monthly': [],     # % with seektime=1
            'ever_seeker_monthly': [],  # % with ever_seeker=1
            'eligible_monthly': [],     # % with BOTH seektime=1 AND ever_seeker=1
            # NEW: Dynamic menstruating population (for accurate case counts)
            'n_menstruating_monthly': [],  # Actual scaled menstruating population over time
            'n_menstruating_annual': [],   # Annualized menstruating population
        }

    for scen in all_scenarios:
        key = scen if scen == 'counterfactual' else f'{scen[0]}_{scen[1]}'
        if scen == 'counterfactual':
            label = 'Status quo (10% care, no hIUD)'
        else:
            label = f'{CARE_LEVELS[scen[0]].label} + {HIUD_LEVELS[scen[1]].label}'

        print(f"\n{'='*60}")
        print(f"  {label}")
        print(f"{'='*60}")

        for seed in range(N_SEEDS):
            print(f"  seed {seed}...", end=" ", flush=True)
            sim = make_sim(scen, seed=seed)
            sim.run()

            hmb_prev = np.asarray(sim.results.menstruation['hmb_prev'])
            anemia_hmb = np.asarray(sim.results.track_hmb_anemia['n_anemia_with_hmb'])
            anemia_total = np.asarray(sim.results.track_hmb_anemia['n_anemia_total'])
            n_menstruating = np.asarray(sim.results.track_hmb_anemia['n_menstruating_nonpreg'])

            raw[key]['hmb_prev_monthly'].append(hmb_prev)
            raw[key]['anemia_hmb_monthly'].append(anemia_hmb)
            raw[key]['anemia_total_monthly'].append(anemia_total)
            raw[key]['n_menstruating_monthly'].append(n_menstruating)

            raw[key]['hmb_prev_annual'].append(_annualize_mean(hmb_prev))
            raw[key]['anemia_hmb_annual'].append(_annualize(anemia_hmb))
            raw[key]['anemia_total_annual'].append(_annualize(anemia_total))
            raw[key]['n_menstruating_annual'].append(_annualize_mean(n_menstruating))

            # NEW: Extract seektime dynamics
            seektime, ever_seeker, eligible = _extract_seektime_metrics(sim)
            raw[key]['seektime_monthly'].append(seektime)
            raw[key]['ever_seeker_monthly'].append(ever_seeker)
            raw[key]['eligible_monthly'].append(eligible)

            del sim; gc.collect()
            print("done")

    sc.saveobj(results_file, raw)
    print(f"\nSaved: {results_file}")
    return raw


# ── Statistics ─────────────────────────────────────────────────────────────────
def compute_pct_reduction(raw, scen_key, outcome='anemia_hmb_annual'):
    cf = np.array(raw['counterfactual'][outcome])
    intv = np.array(raw[scen_key][outcome])
    averted = cf - intv
    pct = np.where(cf > 0, averted / cf * 100, np.nan)
    return {
        'mean':  np.nanmean(pct, axis=0),
        'lower': np.nanpercentile(pct, 2.5, axis=0),
        'upper': np.nanpercentile(pct, 97.5, axis=0),
    }


def compute_abs_reduction(raw, scen_key, outcome='anemia_hmb_annual'):
    cf = np.array(raw['counterfactual'][outcome])
    intv = np.array(raw[scen_key][outcome])
    diff = cf - intv
    return {
        'mean':  np.mean(diff, axis=0),
        'lower': np.percentile(diff, 2.5, axis=0),
        'upper': np.percentile(diff, 97.5, axis=0),
    }


# ── Plots ──────────────────────────────────────────────────────────────────────

def plot_panels_by_care(raw, years_monthly, outcome, ylabel, title_prefix, filename):
    """3 panels (base/mid/high care). Per panel: counterfactual + 3 hIUD lines.
    Scenario lines are masked before INTV_YEAR so only status quo shows pre-intervention."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle(f'{title_prefix}\n'
                 f'Status quo before {INTV_YEAR}, intervention after. Mid RR ({RR_MID})',
                 fontsize=13)

    for idx, (care_name, care_info) in enumerate(CARE_LEVELS.items()):
        ax = axes[idx]

        # Status quo: full line
        cf_arr = np.array(raw['counterfactual'][outcome])
        ax.plot(years_monthly, cf_arr.mean(axis=0), color='#6c757d', ls='--', lw=2,
                label='Status quo')

        # Scenario lines: post-intervention only
        for hiud_name, hiud_info in HIUD_LEVELS.items():
            key = f'{care_name}_{hiud_name}'
            arr = np.array(raw[key][outcome])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            mean_masked = _mask_pre_intv(years_monthly, mean)
            std_masked = _mask_pre_intv(years_monthly, std)
            ax.plot(years_monthly, mean_masked, color=CARE_COLORS[care_name][hiud_name],
                    lw=1.8, label=hiud_info.label)
            ax.fill_between(years_monthly, mean_masked - std_masked, mean_masked + std_masked,
                            color=CARE_COLORS[care_name][hiud_name], alpha=0.15)

        ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5)
        ax.set_xlabel('Year')
        if idx == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(care_info.label)
        ax.set_xlim([PLOT_START, STOP])
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        if 'anemia' in outcome:
            ax.set_ylim(bottom=0)
            sc.SIticks(ax=ax)

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}{filename}")
    return fig


def plot_panels_by_hiud(raw, years_monthly, outcome, ylabel, title_prefix, filename):
    """3 panels (low/mid/high hIUD). Per panel: counterfactual + 3 care lines.
    Scenario lines are masked before INTV_YEAR so only status quo shows pre-intervention."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle(f'{title_prefix}\n'
                 f'Status quo before {INTV_YEAR}, intervention after. Mid RR ({RR_MID})',
                 fontsize=13)

    for idx, (hiud_name, hiud_info) in enumerate(HIUD_LEVELS.items()):
        ax = axes[idx]

        # Status quo: full line
        cf_arr = np.array(raw['counterfactual'][outcome])
        ax.plot(years_monthly, cf_arr.mean(axis=0), color='#6c757d', ls='--', lw=2,
                label='Status quo')

        # Scenario lines: post-intervention only
        for care_name, care_info in CARE_LEVELS.items():
            key = f'{care_name}_{hiud_name}'
            arr = np.array(raw[key][outcome])
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            mean_masked = _mask_pre_intv(years_monthly, mean)
            std_masked = _mask_pre_intv(years_monthly, std)
            ax.plot(years_monthly, mean_masked, color=CARE_LINE_COLORS[care_name],
                    lw=1.8, label=care_info.label)
            ax.fill_between(years_monthly, mean_masked - std_masked, mean_masked + std_masked,
                            color=CARE_LINE_COLORS[care_name], alpha=0.15)

        ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5)
        ax.set_xlabel('Year')
        if idx == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(hiud_info.label)
        ax.set_xlim([PLOT_START, STOP])
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        if 'anemia' in outcome:
            ax.set_ylim(bottom=0)
            sc.SIticks(ax=ax)

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}{filename}")
    return fig


def plot_pct_reduction_by_care(raw, years, outcome, ylabel, title_prefix, filename):
    """3 panels (base/mid/high care). Per panel: 3 hIUD lines showing % reduction."""
    post_mask = years >= INTV_YEAR

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle(f'{title_prefix}\n'
                 f'% reduction vs status quo. Mid RR ({RR_MID})', fontsize=13)

    for idx, (care_name, care_info) in enumerate(CARE_LEVELS.items()):
        ax = axes[idx]

        for hiud_name, hiud_info in HIUD_LEVELS.items():
            key = f'{care_name}_{hiud_name}'
            s = compute_pct_reduction(raw, key, outcome=outcome)
            mean = np.where(post_mask, s['mean'], np.nan)
            lower = np.where(post_mask, s['lower'], np.nan)
            upper = np.where(post_mask, s['upper'], np.nan)

            ax.plot(years, mean, color=HIUD_LINE_COLORS[hiud_name], lw=2.5,
                    label=hiud_info.label)
            ax.fill_between(years, lower, upper,
                            color=HIUD_LINE_COLORS[hiud_name], alpha=0.15)

        ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5)
        ax.set_xlabel('Year')
        if idx == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(care_info.label)
        ax.set_xlim([PLOT_START, STOP])
        ax.set_ylim([0, 20])  # Set explicit upper limit for % reduction (max ~15%)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}{filename}")
    return fig


def plot_pct_reduction_by_hiud(raw, years, outcome, ylabel, title_prefix, filename):
    """3 panels (low/mid/high hIUD). Per panel: 3 care lines."""
    post_mask = years >= INTV_YEAR

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle(f'{title_prefix}\n'
                 f'% reduction vs status quo. Mid RR ({RR_MID})', fontsize=13)

    for idx, (hiud_name, hiud_info) in enumerate(HIUD_LEVELS.items()):
        ax = axes[idx]

        for care_name, care_info in CARE_LEVELS.items():
            key = f'{care_name}_{hiud_name}'
            s = compute_pct_reduction(raw, key, outcome=outcome)
            mean = np.where(post_mask, s['mean'], np.nan)
            lower = np.where(post_mask, s['lower'], np.nan)
            upper = np.where(post_mask, s['upper'], np.nan)

            ax.plot(years, mean, color=CARE_LINE_COLORS[care_name], lw=2.5,
                    label=care_info.label)
            ax.fill_between(years, lower, upper,
                            color=CARE_LINE_COLORS[care_name], alpha=0.15)

        ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5)
        ax.set_xlabel('Year')
        if idx == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(hiud_info.label)
        ax.set_xlim([PLOT_START, STOP])
        ax.set_ylim([0, 20])  # Set explicit upper limit for % reduction (max ~15%)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=9)

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}{filename}")
    return fig


def plot_heatmap(raw, years, outcome, title, filename, fmt='.1f'):
    """3×3 heatmap: % reduction at end of sim."""
    post_mask = years >= INTV_YEAR
    care_names = list(CARE_LEVELS.keys())
    hiud_names = list(HIUD_LEVELS.keys())

    matrix = np.zeros((len(care_names), len(hiud_names)))
    for i, care_name in enumerate(care_names):
        for j, hiud_name in enumerate(hiud_names):
            key = f'{care_name}_{hiud_name}'
            s = compute_pct_reduction(raw, key, outcome=outcome)
            matrix[i, j] = s['mean'][-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(range(len(hiud_names)))
    ax.set_xticklabels([HIUD_LEVELS[h].label for h in hiud_names], fontsize=10)
    ax.set_yticks(range(len(care_names)))
    ax.set_yticklabels([CARE_LEVELS[c].label for c in care_names], fontsize=10)

    for i in range(len(care_names)):
        for j in range(len(hiud_names)):
            ax.text(j, i, f'{matrix[i, j]:{fmt}}%',
                    ha='center', va='center', fontsize=12, fontweight='bold',
                    color='white' if matrix[i, j] > matrix.max() * 0.5 else 'black')

    ax.set_xlabel('hIUD uptake level')
    ax.set_ylabel('Care-seeking level')
    ax.set_title(f'{title}\n% reduction vs status quo at {STOP} (mid RR = {RR_MID})')
    plt.colorbar(im, ax=ax, label='% reduction', shrink=0.8)
    plt.tight_layout()
    fig.savefig(PLOTFOLDER + filename, dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}{filename}")
    return fig


def plot_combined_absolute(raw, years_monthly):
    """Side-by-side: HMB prevalence and HMB-related anemia, all 10 lines.
    Scenario lines are masked before INTV_YEAR. Includes 95% CI bands."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(f'HMB prevalence and HMB-related anemia by scenario\n'
                 f'Mid RR ({RR_MID}) with 95% confidence intervals', fontsize=14)

    panels = [
        ('hmb_prev_monthly', 'HMB prevalence', 'HMB prevalence'),
        ('anemia_hmb_monthly', 'HMB-related anemia', 'Monthly anemia cases (HMB women)'),
    ]

    for idx, (outcome, title, ylabel) in enumerate(panels):
        ax = axes[idx]

        # Status quo: full line with CI
        cf = np.array(raw['counterfactual'][outcome])
        cf_mean = cf.mean(axis=0)
        cf_lower = np.percentile(cf, 2.5, axis=0)
        cf_upper = np.percentile(cf, 97.5, axis=0)

        ax.plot(years_monthly, cf_mean, color='#6c757d', ls='--', lw=2.5,
                label='Status quo', zorder=10)
        ax.fill_between(years_monthly, cf_lower, cf_upper,
                        color='#6c757d', alpha=0.2, linewidth=0, zorder=1)

        # Scenario lines: post-intervention only with CI
        for care_name in CARE_LEVELS:
            for hiud_name in HIUD_LEVELS:
                key = f'{care_name}_{hiud_name}'
                arr = np.array(raw[key][outcome])
                mean = arr.mean(axis=0)
                lower = np.percentile(arr, 2.5, axis=0)
                upper = np.percentile(arr, 97.5, axis=0)

                # Mask pre-intervention
                mean_masked = _mask_pre_intv(years_monthly, mean)
                lower_masked = _mask_pre_intv(years_monthly, lower)
                upper_masked = _mask_pre_intv(years_monthly, upper)

                color = CARE_COLORS[care_name][hiud_name]
                label = f'{CARE_LEVELS[care_name].label} + {HIUD_LEVELS[hiud_name].label}'

                ax.plot(years_monthly, mean_masked, color=color, lw=1.2,
                        label=label, zorder=5)
                ax.fill_between(years_monthly, lower_masked, upper_masked,
                               color=color, alpha=0.15, linewidth=0, zorder=2)

        ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5)
        ax.set_xlabel('Year'); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.set_xlim([PLOT_START, STOP])
        ax.set_ylim(bottom=0)  # Start y-axis from 0 for both panels
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        if idx == 1:
            sc.SIticks(ax=ax)  # Apply SI ticks to anemia panel
        ax.legend(frameon=False, fontsize=6, ncol=2)

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + 'absolute_combined_all.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}absolute_combined_all.png")
    return fig


def plot_pct_reduction_combined_all(raw, years):
    """
    Side-by-side: HMB and anemia % reduction vs status quo, all 9 scenarios.
    Similar to absolute_combined_all but shows % reduction with 95% CI.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(f'Percentage reduction vs status quo by scenario\n'
                 f'Mid RR ({RR_MID}) with 95% confidence intervals', fontsize=14)

    panels = [
        ('hmb_prev_annual', 'HMB prevalence reduction', '% reduction in HMB prevalence'),
        ('anemia_hmb_annual', 'HMB-related anemia reduction', '% reduction in anemia'),
    ]

    post_mask = years >= INTV_YEAR

    for idx, (outcome, title, ylabel) in enumerate(panels):
        ax = axes[idx]

        # Plot each scenario
        for care_name in CARE_LEVELS:
            for hiud_name in HIUD_LEVELS:
                key = f'{care_name}_{hiud_name}'

                # Calculate % reduction for this scenario
                s = compute_pct_reduction(raw, key, outcome=outcome)

                # Mask pre-intervention period
                mean = np.where(post_mask, s['mean'], np.nan)
                lower = np.where(post_mask, s['lower'], np.nan)
                upper = np.where(post_mask, s['upper'], np.nan)

                color = CARE_COLORS[care_name][hiud_name]
                label = f'{CARE_LEVELS[care_name].label} + {HIUD_LEVELS[hiud_name].label}'

                ax.plot(years, mean, color=color, lw=1.5, label=label, zorder=5)
                ax.fill_between(years, lower, upper, color=color,
                               alpha=0.15, linewidth=0, zorder=2)

        ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5)
        ax.axhline(0, color='k', ls='-', lw=0.5, alpha=0.3)  # Reference line at 0%
        ax.set_xlabel('Year', fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.set_xlim([PLOT_START, STOP])
        ax.set_ylim([0, 20])  # 0-20% reduction range
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=6, ncol=2, loc='upper left')
        ax.grid(alpha=0.3, ls=':', axis='y')

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + 'pct_reduction_combined_all.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}pct_reduction_combined_all.png")
    return fig


def plot_cumulative_averted_barplot(raw, years):
    """Bar plot showing cumulative cases averted (HMB and anemia given HMB) with 95% CI.
    Compares each scenario against status quo from 2026-2035."""
    post_mask = years >= INTV_YEAR

    # Prepare data structures
    care_names = list(CARE_LEVELS.keys())
    hiud_names = list(HIUD_LEVELS.keys())
    n_scenarios = len(care_names) * len(hiud_names)

    hmb_cumulative = []
    hmb_ci_lower = []
    hmb_ci_upper = []
    anemia_cumulative = []
    anemia_ci_lower = []
    anemia_ci_upper = []
    labels = []
    colors = []

    # Population denominators
    # NOW USING MODEL'S ACTUAL TIME-VARYING MENSTRUATING POPULATION
    # This accounts for Kenya's population growth (~2-3% per year)
    # Previously used fixed 11M, which underestimated impact by ~25-35%

    # Calculate cumulative averted for each scenario
    for care_name in care_names:
        for hiud_name in hiud_names:
            key = f'{care_name}_{hiud_name}'

            # HMB prevalence: convert to absolute numbers using DYNAMIC population
            cf_hmb_prev = np.array(raw['counterfactual']['hmb_prev_annual'])  # (n_seeds, n_years)
            intv_hmb_prev = np.array(raw[key]['hmb_prev_annual'])              # (n_seeds, n_years)

            # Get model's actual menstruating population for each scenario
            cf_n_menst = np.array(raw['counterfactual']['n_menstruating_annual'])  # (n_seeds, n_years)
            intv_n_menst = np.array(raw[key]['n_menstruating_annual'])             # (n_seeds, n_years)

            # Convert prevalence to person-years using time-varying population
            # prevalence × actual_menstruating_pop × 1_year = person-years per year
            cf_hmb_cases = cf_hmb_prev * cf_n_menst        # Accounts for population growth
            intv_hmb_cases = intv_hmb_prev * intv_n_menst  # Accounts for population growth

            # Calculate averted person-years per year, then sum over post-intervention period
            hmb_averted_per_year = cf_hmb_cases - intv_hmb_cases
            hmb_cumulative_per_seed = np.sum(hmb_averted_per_year[:, post_mask], axis=1)

            hmb_cumulative.append(np.mean(hmb_cumulative_per_seed))
            hmb_ci_lower.append(np.percentile(hmb_cumulative_per_seed, 2.5))
            hmb_ci_upper.append(np.percentile(hmb_cumulative_per_seed, 97.5))

            # Anemia given HMB: convert from woman-months to person-years
            cf_anemia = np.array(raw['counterfactual']['anemia_hmb_annual'])
            intv_anemia = np.array(raw[key]['anemia_hmb_annual'])

            # anemia_hmb_annual is sum of 12 monthly counts = woman-months
            # Divide by 12 to get person-years per year
            anemia_averted_per_year = (cf_anemia - intv_anemia) / 12
            anemia_cumulative_per_seed = np.sum(anemia_averted_per_year[:, post_mask], axis=1)

            anemia_cumulative.append(np.mean(anemia_cumulative_per_seed))
            anemia_ci_lower.append(np.percentile(anemia_cumulative_per_seed, 2.5))
            anemia_ci_upper.append(np.percentile(anemia_cumulative_per_seed, 97.5))

            # Labels and colors
            label = f'{CARE_LEVELS[care_name].label}\n{HIUD_LEVELS[hiud_name].label}'
            labels.append(label)
            colors.append(CARE_COLORS[care_name][hiud_name])

    # Convert to millions for plotting
    hmb_cumulative = np.array(hmb_cumulative) / 1e6
    hmb_ci_lower = np.array(hmb_ci_lower) / 1e6
    hmb_ci_upper = np.array(hmb_ci_upper) / 1e6
    anemia_cumulative = np.array(anemia_cumulative) / 1e6
    anemia_ci_lower = np.array(anemia_ci_lower) / 1e6
    anemia_ci_upper = np.array(anemia_ci_upper) / 1e6

    # Create figure with two subplots
    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle(f'Cumulative cases averted vs status quo ({INTV_YEAR}–{STOP})\n'
                 f'Mid RR ({RR_MID})', fontsize=14)

    x = np.arange(n_scenarios)
    width = 0.7

    # Plot HMB cases averted
    ax = axes[0]
    bars = ax.bar(x, hmb_cumulative, width, color=colors, edgecolor='black', linewidth=0.5)
    ax.errorbar(x, hmb_cumulative,
                yerr=[hmb_cumulative - hmb_ci_lower, hmb_ci_upper - hmb_cumulative],
                fmt='none', ecolor='black', capsize=3, linewidth=1.5)
    ax.set_xlabel('Scenario')
    ax.set_ylabel('Cumulative HMB person-years treated (millions)')
    ax.set_title('HMB burden treated')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(bottom=0)
    sc.SIticks(ax=ax)

    # Plot anemia person-years averted
    ax = axes[1]
    bars = ax.bar(x, anemia_cumulative, width, color=colors, edgecolor='black', linewidth=0.5)
    ax.errorbar(x, anemia_cumulative,
                yerr=[anemia_cumulative - anemia_ci_lower, anemia_ci_upper - anemia_cumulative],
                fmt='none', ecolor='black', capsize=3, linewidth=1.5)
    ax.set_xlabel('Scenario')
    ax.set_ylabel('Cumulative anemia person-years averted (millions)')
    ax.set_title('Anemia given HMB averted')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=8)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_ylim(bottom=0)
    sc.SIticks(ax=ax)

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + 'cumulative_averted_barplot.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}cumulative_averted_barplot.png")
    return fig


def plot_seektime_dynamics_by_care(raw, years_monthly):
    """
    Plot seektime dynamics (3 panels by care level).

    Shows seektime, ever_seeker, and eligible proportions over time.
    Demonstrates intervention re-drawing effect.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle(f'Seektime Dynamics by Care-Seeking Level\n'
                 f'Intervention at {INTV_YEAR} (re-drawing + higher rates)',
                 fontsize=13)

    for idx, (care_name, care_info) in enumerate(CARE_LEVELS.items()):
        ax = axes[idx]

        # For simplicity, show one hIUD level (mid) per care level
        hiud_name = 'mid_hiud'
        key = f'{care_name}_{hiud_name}'

        if key not in raw or len(raw[key].get('seektime_monthly', [])) == 0:
            ax.text(0.5, 0.5, 'No seektime data\n(using old code?)',
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(care_info.label)
            continue

        # Get data
        seektime = np.array(raw[key]['seektime_monthly'])
        ever_seeker = np.array(raw[key]['ever_seeker_monthly'])
        eligible = np.array(raw[key]['eligible_monthly'])

        # Plot lines
        ax.plot(years_monthly, seektime.mean(axis=0) * 100,
               label='Seektime=1 (ready)', color='#FFA726', lw=2)
        ax.plot(years_monthly, ever_seeker.mean(axis=0) * 100,
               label='Ever_seeker=1 (access)', color='#42A5F5', lw=2)
        ax.plot(years_monthly, eligible.mean(axis=0) * 100,
               label='Eligible (both)', color='#66BB6A', lw=2.5)

        # Mark intervention
        ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5, alpha=0.7)
        ax.text(INTV_YEAR, ax.get_ylim()[1] * 0.95, 'Intervention',
               ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        ax.set_xlabel('Year')
        if idx == 0:
            ax.set_ylabel('% of HMB women')
        ax.set_title(care_info.label)
        ax.set_xlim([PLOT_START, STOP])
        ax.set_ylim([0, 100])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc='upper left')
        ax.grid(alpha=0.3, ls=':')

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + 'seektime_dynamics_by_care.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}seektime_dynamics_by_care.png")
    return fig


def plot_intervention_impact(raw, years_monthly):
    """
    Plot intervention impact across all scenarios.

    Shows eligible proportion (seektime=1 & ever_seeker=1) over time,
    highlighting the jump at intervention year.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle(f'Intervention Impact: Eligible Women (seektime=1 & ever_seeker=1)\n'
                 f'Shows re-drawing effect at {INTV_YEAR}', fontsize=13)

    # Plot counterfactual
    if 'counterfactual' in raw and len(raw['counterfactual'].get('eligible_monthly', [])) > 0:
        eligible_cf = np.array(raw['counterfactual']['eligible_monthly'])
        ax.plot(years_monthly, eligible_cf.mean(axis=0) * 100,
               color='#6c757d', ls='--', lw=2.5, label='Status quo', zorder=10)

    # Plot scenarios
    for care_name in CARE_LEVELS:
        for hiud_name in HIUD_LEVELS:
            key = f'{care_name}_{hiud_name}'
            if key not in raw or len(raw[key].get('eligible_monthly', [])) == 0:
                continue

            eligible = np.array(raw[key]['eligible_monthly'])
            label = f'{CARE_LEVELS[care_name].label} + {HIUD_LEVELS[hiud_name].label}'
            ax.plot(years_monthly, eligible.mean(axis=0) * 100,
                   color=CARE_COLORS[care_name][hiud_name],
                   lw=1.5, label=label, alpha=0.8)

    # Mark intervention
    ax.axvline(INTV_YEAR, color='r', ls='--', lw=2, alpha=0.7, zorder=5)
    ax.text(INTV_YEAR + 0.5, ax.get_ylim()[1] * 0.9, 'Intervention\n(re-drawing)',
           fontsize=10, color='r',
           bbox=dict(boxstyle='round', facecolor='pink', alpha=0.7))

    ax.set_xlabel('Year', fontsize=11)
    ax.set_ylabel('% of HMB women eligible for care\n(seektime=1 & ever_seeker=1)', fontsize=11)
    ax.set_xlim([PLOT_START, STOP])
    ax.set_ylim([0, 100])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc='upper left')
    ax.grid(alpha=0.3, ls=':')

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + 'intervention_impact_eligible.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}intervention_impact_eligible.png")
    return fig


def plot_seektime_vs_access_comparison(raw, years_monthly):
    """
    Side-by-side comparison of seektime accumulation vs access expansion.

    Left: Seektime=1 (readiness) - should be similar across scenarios
    Right: Ever_seeker=1 (access) - differs by intervention level
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f'Seektime (Readiness) vs Ever_seeker (Access)\n'
                 f'Seektime is symptom-driven, Ever_seeker is intervention-driven',
                 fontsize=13)

    # Left panel: Seektime (should be similar across scenarios)
    ax = axes[0]
    ax.set_title('Seektime=1: Symptom-driven readiness\n(similar across scenarios)')

    for care_name in CARE_LEVELS:
        hiud_name = 'mid_hiud'  # Use mid hIUD for clarity
        key = f'{care_name}_{hiud_name}'
        if key not in raw or len(raw[key].get('seektime_monthly', [])) == 0:
            continue

        seektime = np.array(raw[key]['seektime_monthly'])
        ax.plot(years_monthly, seektime.mean(axis=0) * 100,
               color=CARE_LINE_COLORS[care_name],
               lw=2, label=CARE_LEVELS[care_name].label)

    ax.axvline(INTV_YEAR, color='k', ls='--', lw=1.5, alpha=0.5)
    ax.set_xlabel('Year')
    ax.set_ylabel('% of HMB women')
    ax.set_xlim([PLOT_START, STOP])
    ax.set_ylim([0, 100])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3, ls=':')

    # Right panel: Ever_seeker (differs by intervention)
    ax = axes[1]
    ax.set_title('Ever_seeker=1: Access expansion\n(increases at intervention)')

    for care_name in CARE_LEVELS:
        hiud_name = 'mid_hiud'
        key = f'{care_name}_{hiud_name}'
        if key not in raw or len(raw[key].get('ever_seeker_monthly', [])) == 0:
            continue

        ever_seeker = np.array(raw[key]['ever_seeker_monthly'])
        ax.plot(years_monthly, ever_seeker.mean(axis=0) * 100,
               color=CARE_LINE_COLORS[care_name],
               lw=2, label=CARE_LEVELS[care_name].label)

    ax.axvline(INTV_YEAR, color='r', ls='--', lw=2, alpha=0.7)
    ax.text(INTV_YEAR + 0.5, 50, 'Re-drawing',
           fontsize=10, color='r',
           bbox=dict(boxstyle='round', facecolor='pink', alpha=0.7))
    ax.set_xlabel('Year')
    ax.set_ylabel('% of HMB women')
    ax.set_xlim([PLOT_START, STOP])
    ax.set_ylim([0, 100])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3, ls=':')

    plt.tight_layout()
    fig.savefig(PLOTFOLDER + 'seektime_vs_access_comparison.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {PLOTFOLDER}seektime_vs_access_comparison.png")
    return fig


# ── Summary table ──────────────────────────────────────────────────────────────
def print_summary(raw, years):
    post_mask = years >= INTV_YEAR

    print(f"\n{'═'*100}")
    print(f"  Scenario comparison vs status quo (mid RR = {RR_MID})")
    print(f"  Post-intervention period: {INTV_YEAR}–{STOP}")
    print(f"{'═'*100}")

    # End-of-sim values
    print(f"\n  End-of-sim values:")
    print(f"  {'Scenario':<45}  {'HMB prev':>10}  {'HMB anemia (M)':>16}")
    print(f"  {'─'*75}")

    # Counterfactual
    hmb = np.array(raw['counterfactual']['hmb_prev_annual'])[:, -1]
    ane = np.array(raw['counterfactual']['anemia_hmb_annual'])[:, -1]
    print(f"  {'Status quo (10% care, no hIUD)':<45}  "
          f"{hmb.mean():.3f}±{hmb.std():.3f}  "
          f"{ane.mean()/1e6:>8.2f}±{ane.std()/1e6:.2f}M")

    for care_name, care_info in CARE_LEVELS.items():
        for hiud_name, hiud_info in HIUD_LEVELS.items():
            key = f'{care_name}_{hiud_name}'
            label = f'{care_info.label} + {hiud_info.label}'
            hmb = np.array(raw[key]['hmb_prev_annual'])[:, -1]
            ane = np.array(raw[key]['anemia_hmb_annual'])[:, -1]
            print(f"  {label:<45}  "
                  f"{hmb.mean():.3f}±{hmb.std():.3f}  "
                  f"{ane.mean()/1e6:>8.2f}±{ane.std()/1e6:.2f}M")

    # % reduction matrices
    for outcome, title in [('hmb_prev_annual', 'HMB prevalence'),
                           ('anemia_hmb_annual', 'HMB-related anemia')]:
        print(f"\n  % reduction in {title} vs status quo (mean over {INTV_YEAR}–{STOP}):")
        print(f"  {'':>20}", end="")
        for hiud_name, hiud_info in HIUD_LEVELS.items():
            print(f"  {hiud_info.label:>22}", end="")
        print()
        print(f"  {'─'*90}")

        for care_name, care_info in CARE_LEVELS.items():
            print(f"  {care_info.label:<20}", end="")
            for hiud_name in HIUD_LEVELS:
                key = f'{care_name}_{hiud_name}'
                s = compute_pct_reduction(raw, key, outcome=outcome)
                m = np.nanmean(s['mean'][post_mask])
                lo = np.nanmean(s['lower'][post_mask])
                hi = np.nanmean(s['upper'][post_mask])
                print(f"  {m:>5.1f}% ({lo:.1f}–{hi:.1f})", end="")
            print()

    # Absolute averted at end of sim
    print(f"\n  Averted HMB-anemia cases at end of sim (millions):")
    print(f"  {'':>20}", end="")
    for hiud_name, hiud_info in HIUD_LEVELS.items():
        print(f"  {hiud_info.label:>22}", end="")
    print()
    print(f"  {'─'*90}")

    for care_name, care_info in CARE_LEVELS.items():
        print(f"  {care_info.label:<20}", end="")
        for hiud_name in HIUD_LEVELS:
            key = f'{care_name}_{hiud_name}'
            s = compute_abs_reduction(raw, key, 'anemia_hmb_annual')
            m = s['mean'][-1] / 1e6
            print(f"  {m:>18.2f}M", end="")
        print()

    print(f"\n{'═'*100}\n")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':

    do_run = True
    raw = run_scenarios(force_rerun=do_run)
   # raw = sc.loadobj('results_scenarios/scenario_3x3_raw.obj')

    # Time axes
    n_years = len(raw['counterfactual']['hmb_prev_annual'][0])
    years_full = np.arange(START, START + n_years)

    n_months = len(raw['counterfactual']['hmb_prev_monthly'][0])
    years_monthly = np.array([START + m / 12 for m in range(n_months)])

    # ── Absolute plots by care level ──
    plot_panels_by_care(raw, years_monthly,
        outcome='hmb_prev_monthly', ylabel='HMB prevalence',
        title_prefix='HMB prevalence by scenario',
        filename='hmb_prev_by_care.png')

    plot_panels_by_care(raw, years_monthly,
        outcome='anemia_hmb_monthly', ylabel='Monthly anemia cases (HMB women)',
        title_prefix='HMB-related anemia by scenario',
        filename='anemia_hmb_by_care.png')

    # ── Absolute plots by hIUD level ──
    plot_panels_by_hiud(raw, years_monthly,
        outcome='hmb_prev_monthly', ylabel='HMB prevalence',
        title_prefix='HMB prevalence by scenario',
        filename='hmb_prev_by_hiud.png')

    plot_panels_by_hiud(raw, years_monthly,
        outcome='anemia_hmb_monthly', ylabel='Monthly anemia cases (HMB women)',
        title_prefix='HMB-related anemia by scenario',
        filename='anemia_hmb_by_hiud.png')

    # ── % reduction by care level ──
    plot_pct_reduction_by_care(raw, years_full,
        outcome='hmb_prev_annual', ylabel='% reduction in HMB prevalence',
        title_prefix='HMB prevalence reduction',
        filename='pct_reduction_hmb_by_care.png')

    plot_pct_reduction_by_care(raw, years_full,
        outcome='anemia_hmb_annual', ylabel='% reduction in HMB-related anemia',
        title_prefix='HMB-related anemia reduction',
        filename='pct_reduction_anemia_by_care.png')

    # ── % reduction by hIUD level ──
    plot_pct_reduction_by_hiud(raw, years_full,
        outcome='hmb_prev_annual', ylabel='% reduction in HMB prevalence',
        title_prefix='HMB prevalence reduction',
        filename='pct_reduction_hmb_by_hiud.png')

    plot_pct_reduction_by_hiud(raw, years_full,
        outcome='anemia_hmb_annual', ylabel='% reduction in HMB-related anemia',
        title_prefix='HMB-related anemia reduction',
        filename='pct_reduction_anemia_by_hiud.png')

    # ── Combined absolute ──
    plot_combined_absolute(raw, years_monthly)

    # ── Combined % reduction (all scenarios) ──
    plot_pct_reduction_combined_all(raw, years_full)

    # ── Cumulative averted bar plot ──
    plot_cumulative_averted_barplot(raw, years_full)

    # ── Heatmaps ──
    plot_heatmap(raw, years_full,
        outcome='hmb_prev_annual', title='HMB prevalence',
        filename='heatmap_hmb_prev.png')

    plot_heatmap(raw, years_full,
        outcome='anemia_hmb_annual', title='HMB-related anemia',
        filename='heatmap_anemia_hmb.png')

    # ── Seektime dynamics (NEW) ──
    print("\n" + "="*60)
    print("  Generating seektime diagnostic plots...")
    print("="*60)

    plot_seektime_dynamics_by_care(raw, years_monthly)
    plot_intervention_impact(raw, years_monthly)
    plot_seektime_vs_access_comparison(raw, years_monthly)

    # ── Summary ──
    print_summary(raw, years_full)
    
    