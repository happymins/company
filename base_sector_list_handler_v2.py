import os
import logging
from datetime import datetime, timedelta

import pandas as pd

logger = logging.getLogger(__name__)

MODIFICATION_THRESHOLD = 0.20


class BaseSectorListHandlerV2:
    """Sector list handler with change-detection logic.

    Before (re-)creating sector artifacts, the handler compares the current
    topology / cell CSV data against the previous day's snapshot and decides
    whether a full recalculation is necessary.

    Recalculation is triggered when:
      1. A brand-new site appears or an existing site disappears.
      2. 20 % or more of the cell-level records have been modified.
    """

    def __init__(self, topology_path: str, cell_csv_path: str,
                 sector_list_dir: str, site_col: str = "site_id",
                 cell_col: str = "cell_id"):
        """
        Parameters
        ----------
        topology_path : str
            Path to the current topology CSV.
        cell_csv_path : str
            Path to the current cell CSV.
        sector_list_dir : str
            Directory where date-stamped sector list artifacts are stored.
        site_col : str
            Column name representing the site identifier in both CSVs.
        cell_col : str
            Column name representing the cell identifier in both CSVs.
        """
        self.topology_path = topology_path
        self.cell_csv_path = cell_csv_path
        self.sector_list_dir = sector_list_dir
        self.site_col = site_col
        self.cell_col = cell_col

        self._topology_df: pd.DataFrame | None = None
        self._cell_df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # CSV readers (lazy – cached after first call)
    # ------------------------------------------------------------------
    def _read_topology(self) -> pd.DataFrame:
        if self._topology_df is None:
            logger.info("Reading topology CSV: %s", self.topology_path)
            self._topology_df = pd.read_csv(self.topology_path)
        return self._topology_df

    def _read_cell_csv(self) -> pd.DataFrame:
        if self._cell_df is None:
            logger.info("Reading cell CSV: %s", self.cell_csv_path)
            self._cell_df = pd.read_csv(self.cell_csv_path)
        return self._cell_df

    # ------------------------------------------------------------------
    # Previous-day helpers
    # ------------------------------------------------------------------
    def _prev_sector_list_path(self, target_date: datetime) -> str | None:
        """Return the path of the previous day's sector list file, or None."""
        prev_date = target_date - timedelta(days=1)
        prev_file = os.path.join(
            self.sector_list_dir,
            f"sector_list_{prev_date.strftime('%Y%m%d')}.csv",
        )
        if os.path.isfile(prev_file):
            return prev_file
        return None

    def _load_prev_sector_list(self, target_date: datetime) -> pd.DataFrame | None:
        path = self._prev_sector_list_path(target_date)
        if path is None:
            logger.info("No previous-day sector list found – will recalculate.")
            return None
        logger.info("Loading previous sector list: %s", path)
        return pd.read_csv(path)

    # ------------------------------------------------------------------
    # Change-detection
    # ------------------------------------------------------------------
    def _check_site_changes(self, current_sites: set, prev_sites: set) -> bool:
        """Condition 1: new sites added or existing sites removed."""
        added = current_sites - prev_sites
        removed = prev_sites - current_sites
        if added:
            logger.info("New sites detected: %s", added)
        if removed:
            logger.info("Removed sites detected: %s", removed)
        return bool(added or removed)

    def _check_modification_ratio(self, current_df: pd.DataFrame,
                                  prev_df: pd.DataFrame) -> bool:
        """Condition 2: >= 20 % of cell records modified.

        A "modification" is any row whose cell_id exists in both snapshots
        but whose remaining column values differ, plus rows that were added
        or removed.
        """
        current_keys = set(current_df[self.cell_col])
        prev_keys = set(prev_df[self.cell_col])

        added_cells = current_keys - prev_keys
        removed_cells = prev_keys - current_keys
        common_cells = current_keys & prev_keys

        compare_cols = [
            c for c in current_df.columns
            if c in prev_df.columns and c != self.cell_col
        ]

        modified_count = 0
        if common_cells and compare_cols:
            cur_common = (
                current_df[current_df[self.cell_col].isin(common_cells)]
                .set_index(self.cell_col)
                .sort_index()
            )
            prev_common = (
                prev_df[prev_df[self.cell_col].isin(common_cells)]
                .set_index(self.cell_col)
                .sort_index()
            )
            cur_compare = cur_common[compare_cols].fillna("")
            prev_compare = prev_common.reindex(
                cur_common.index
            )[compare_cols].fillna("")

            diff_mask = (cur_compare != prev_compare).any(axis=1)
            modified_count = int(diff_mask.sum())

        total_changes = len(added_cells) + len(removed_cells) + modified_count
        baseline = max(len(current_keys), len(prev_keys))
        if baseline == 0:
            return False

        ratio = total_changes / baseline
        logger.info(
            "Change ratio: %.2f%% (added=%d, removed=%d, modified=%d, baseline=%d)",
            ratio * 100, len(added_cells), len(removed_cells),
            modified_count, baseline,
        )
        return ratio >= MODIFICATION_THRESHOLD

    def _should_recalculate(self, target_date: datetime) -> bool:
        """Decide whether the sector list must be recalculated.

        Returns True when any of the following hold:
          - No previous-day sector list exists.
          - New sites have been added or existing sites have been removed.
          - 20 % or more of cell records have changed.
        """
        cell_df = self._read_cell_csv()
        prev_df = self._load_prev_sector_list(target_date)

        if prev_df is None:
            return True

        current_sites = set(cell_df[self.site_col].dropna().unique())
        prev_sites = set(prev_df[self.site_col].dropna().unique())

        if self._check_site_changes(current_sites, prev_sites):
            logger.info("Site-level change detected → recalculate.")
            return True

        if self._check_modification_ratio(cell_df, prev_df):
            logger.info("Modification ratio >= %.0f%% → recalculate.",
                        MODIFICATION_THRESHOLD * 100)
            return True

        logger.info("No significant changes detected → reuse previous sector list.")
        return False

    # ------------------------------------------------------------------
    # Sector-list generation (override in subclass for real logic)
    # ------------------------------------------------------------------
    def _generate_sector_list(self, topology_df: pd.DataFrame,
                              cell_df: pd.DataFrame) -> pd.DataFrame:
        """Build the sector list from topology + cell data.

        Override this method in a subclass with the actual calculation.
        """
        raise NotImplementedError(
            "Subclasses must implement _generate_sector_list()"
        )

    def _save_sector_list(self, sector_df: pd.DataFrame,
                          target_date: datetime) -> str:
        os.makedirs(self.sector_list_dir, exist_ok=True)
        out_path = os.path.join(
            self.sector_list_dir,
            f"sector_list_{target_date.strftime('%Y%m%d')}.csv",
        )
        sector_df.to_csv(out_path, index=False)
        logger.info("Sector list saved: %s", out_path)
        return out_path

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------
    def create_sector_artifacts(self, target_date: datetime | None = None):
        """Create sector artifacts with automatic change detection.

        Before performing the (potentially expensive) full calculation,
        this method reads the topology / cell CSV and compares them
        against the previous day's sector list.  If no significant
        change is found, the previous sector list is reused as-is.
        """
        if target_date is None:
            target_date = datetime.now()

        logger.info("=== create_sector_artifacts  date=%s ===",
                     target_date.strftime("%Y-%m-%d"))

        # Step 1 – read current data (cached, reusable by later stages)
        topology_df = self._read_topology()
        cell_df = self._read_cell_csv()
        logger.info("Topology rows=%d, Cell rows=%d",
                     len(topology_df), len(cell_df))

        # Step 2 – decide whether to recalculate
        if not self._should_recalculate(target_date):
            prev_path = self._prev_sector_list_path(target_date)
            logger.info("Reusing previous sector list: %s", prev_path)
            return prev_path

        # Step 3 – full recalculation
        logger.info("Starting full sector-list recalculation …")
        sector_df = self._generate_sector_list(topology_df, cell_df)
        out_path = self._save_sector_list(sector_df, target_date)
        return out_path
