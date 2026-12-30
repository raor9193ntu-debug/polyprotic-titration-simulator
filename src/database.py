"""內建多質子酸鹼與胺基酸化學資料庫。

每個酸鹼系統皆以統一之質子化模型表示：
- pka_list: 由小到大排列之各階酸解離常數 pKa1, pKa2, ..., pKan。
- z0: 完全質子化態 (j = 0) 的電荷數。第 j 階去質子化態電荷為 z_j = z0 - j。
- z_init: 樣品初始溶解時的表觀物種電荷（由惰性抗衡離子提供 -z_init * c_a 電荷以維持電中性）。
  例如：
    * H3PO4 (中性酸): z0 = 0, z_init = 0
    * Na2CO3 (碳酸鈉, 二元鹼): 完全質子化為 H2CO3 (z0 = 0)，初始態為 CO3^2- (z_init = -2)，Na+ 提供 +2*c_a
    * NH3 (氨水, 一元鹼): 完全質子化為 NH4+ (z0 = +1)，初始態為 NH3 (z_init = 0)
    * Glycine (兩性離子 HGly±): 完全質子化為 H2Gly+ (z0 = +1)，初始態為 HGly± (z_init = 0)
    * Glycine·HCl (甘胺酸鹽酸鹽): 完全質子化為 H2Gly+ (z0 = +1)，初始態為 H2Gly+ (z_init = +1)，Cl- 提供 -c_a
"""

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class AcidBaseSystem:
    """描述一個通用 n 元酸鹼系統的資料結構。"""

    name: str
    formula: str
    pka_list: Tuple[float, ...]
    z0: int
    z_init: int
    default_titrant: str  # "base" (強鹼 NaOH) 或 "acid" (強酸 HCl)
    species_labels: Tuple[str, ...]
    description: str

    @property
    def n_protons(self) -> int:
        return len(self.pka_list)

    @property
    def stoichiometric_equivalents(self) -> int:
        """從初始態滴定至完全去質子化（強鹼滴定）或完全質子化（強酸滴定）的化學計量當量數。"""
        if self.default_titrant == "base":
            # 由 z_init 降至最低電荷 (z0 - n)
            return max(1, self.z_init - (self.z0 - self.n_protons))
        else:
            # 由 z_init 升至最高電荷 z0
            return max(1, self.z0 - self.z_init)


def _format_charge(z: int) -> str:
    if z == 0:
        return ""
    if z == 1:
        return "+"
    if z == -1:
        return "-"
    return f"{z}+" if z > 0 else f"{abs(z)}-"


def create_custom_system(
    name: str,
    pka_list: Sequence[float],
    z0: int = 0,
    z_init: int = 0,
    default_titrant: str = "base",
    description: str = "使用者自訂酸鹼系統",
) -> AcidBaseSystem:
    """驗證並建立使用者自訂之 n 元酸鹼系統。"""
    if len(pka_list) == 0:
        raise ValueError("至少需要提供一個 pKa 值。")
    sorted_pkas = tuple(sorted(float(x) for x in pka_list))
    n = len(sorted_pkas)
    if default_titrant not in ("base", "acid"):
        raise ValueError("default_titrant 必須為 'base' 或 'acid'。")
    if not (z0 - n <= z_init <= z0):
        raise ValueError(f"z_init ({z_init}) 必須介於 z0 - n ({z0 - n}) 與 z0 ({z0}) 之間。")

    labels: List[str] = []
    for j in range(n + 1):
        h_count = n - j
        z_j = z0 - j
        h_part = "" if h_count == 0 else ("H" if h_count == 1 else f"H_{h_count}")
        charge_str = _format_charge(z_j)
        if charge_str:
            labels.append(rf"$\mathrm{{{h_part}A^{{{charge_str}}}}}$")
        else:
            labels.append(rf"$\mathrm{{{h_part}A}}$")

    return AcidBaseSystem(
        name=name,
        formula=f"H{n}A" if n > 1 else "HA",
        pka_list=sorted_pkas,
        z0=z0,
        z_init=z_init,
        default_titrant=default_titrant,
        species_labels=tuple(labels),
        description=description,
    )


# 參考來源：D. C. Harris, Quantitative Chemical Analysis (9th ed.) 25°C 標準值
SYSTEM_DATABASE: Dict[str, AcidBaseSystem] = {
    "磷酸 (H3PO4)": AcidBaseSystem(
        name="磷酸 (Phosphoric Acid)",
        formula="H3PO4",
        pka_list=(2.148, 7.198, 12.375),
        z0=0,
        z_init=0,
        default_titrant="base",
        species_labels=(
            r"$\mathrm{H_3PO_4}$",
            r"$\mathrm{H_2PO_4^-}$",
            r"$\mathrm{HPO_4^{2-}}$",
            r"$\mathrm{PO_4^{3-}}$",
        ),
        description="經典三質子酸；前兩個當量點明顯，第三當量點因 pKa3 = 12.375 過弱而受水的拉平效應掩蓋。",
    ),
    "檸檬酸 (Citric Acid)": AcidBaseSystem(
        name="檸檬酸 (Citric Acid)",
        formula="H3Cit",
        pka_list=(3.128, 4.761, 6.396),
        z0=0,
        z_init=0,
        default_titrant="base",
        species_labels=(
            r"$\mathrm{H_3Cit}$",
            r"$\mathrm{H_2Cit^-}$",
            r"$\mathrm{HCit^{2-}}$",
            r"$\mathrm{Cit^{3-}}$",
        ),
        description="三個 pKa 間距僅約 1.6，相鄰緩衝區高度重疊，前兩個當量點幾乎不可見，為傳統近似法最易失效之典型案例。",
    ),
    "醋酸 (Acetic Acid)": AcidBaseSystem(
        name="醋酸 (Acetic Acid)",
        formula="CH3COOH",
        pka_list=(4.757,),
        z0=0,
        z_init=0,
        default_titrant="base",
        species_labels=(r"$\mathrm{CH_3COOH}$", r"$\mathrm{CH_3COO^-}$"),
        description="典型一元弱酸；低濃度 (< 10⁻⁴ M) 時課本簡化公式與水自解離近似將產生顯著誤差。",
    ),
    "碳酸 (H2CO3)": AcidBaseSystem(
        name="碳酸 (Carbonic Acid)",
        formula="H2CO3",
        pka_list=(6.351, 10.329),
        z0=0,
        z_init=0,
        default_titrant="base",
        species_labels=(
            r"$\mathrm{H_2CO_3}$",
            r"$\mathrm{HCO_3^-}$",
            r"$\mathrm{CO_3^{2-}}$",
        ),
        description="生物體與自然水體關鍵緩衝系統，pKa1 = 6.351 與 pKa2 = 10.329。",
    ),
    "碳酸鈉 (Na2CO3, 強酸滴定)": AcidBaseSystem(
        name="碳酸鈉 (Sodium Carbonate)",
        formula="Na2CO3",
        pka_list=(6.351, 10.329),
        z0=0,
        z_init=-2,
        default_titrant="acid",
        species_labels=(
            r"$\mathrm{H_2CO_3}$",
            r"$\mathrm{HCO_3^-}$",
            r"$\mathrm{CO_3^{2-}}$",
        ),
        description="典型二元弱鹼，以強酸 (HCl) 滴定可觀察 CO₃²⁻ → HCO₃⁻ → H₂CO₃ 兩階突躍。",
    ),
    "草酸 (Oxalic Acid)": AcidBaseSystem(
        name="草酸 (Oxalic Acid)",
        formula="H2C2O4",
        pka_list=(1.250, 4.266),
        z0=0,
        z_init=0,
        default_titrant="base",
        species_labels=(
            r"$\mathrm{H_2C_2O_4}$",
            r"$\mathrm{HC_2O_4^-}$",
            r"$\mathrm{C_2O_4^{2-}}$",
        ),
        description="第一解離相當強 (pKa1 = 1.25)，初點計算不可忽略解離度與二次解離貢獻。",
    ),
    "維生素 C / 抗壞血酸 (Ascorbic Acid)": AcidBaseSystem(
        name="抗壞血酸 (Ascorbic Acid, Vitamin C)",
        formula="H2Asc",
        pka_list=(4.10, 11.79),
        z0=0,
        z_init=0,
        default_titrant="base",
        species_labels=(
            r"$\mathrm{H_2Asc}$",
            r"$\mathrm{HAsc^-}$",
            r"$\mathrm{Asc^{2-}}$",
        ),
        description="二質子弱酸；因 pKa2 = 11.79 極大，水溶液中滴定主要僅見第一當量點。",
    ),
    "甘胺酸鹽酸鹽 (Glycine·HCl)": AcidBaseSystem(
        name="甘胺酸鹽酸鹽 (Glycine Hydrochloride)",
        formula="H2Gly+Cl-",
        pka_list=(2.350, 9.778),
        z0=1,
        z_init=1,
        default_titrant="base",
        species_labels=(
            r"$\mathrm{H_2Gly^+}$",
            r"$\mathrm{HGly^\pm}$",
            r"$\mathrm{Gly^-}$",
        ),
        description="完全質子化胺基酸，以 NaOH 滴定可完整掃描陽離子 → 兩性離子 (等電點 pI = 6.06) → 陰離子。",
    ),
    "氨水 (NH3, 強酸滴定)": AcidBaseSystem(
        name="氨水 (Ammonia)",
        formula="NH3",
        pka_list=(9.245,),
        z0=1,
        z_init=0,
        default_titrant="acid",
        species_labels=(r"$\mathrm{NH_4^+}$", r"$\mathrm{NH_3}$"),
        description="經典一元弱鹼 (pKb = 4.755)，以強酸 (HCl) 滴定於酸性區呈現當量點。",
    ),
    "EDTA (H4Y)": AcidBaseSystem(
        name="乙二胺四乙酸 (EDTA)",
        formula="H4Y",
        pka_list=(2.00, 2.69, 6.13, 10.37),
        z0=0,
        z_init=0,
        default_titrant="base",
        species_labels=(
            r"$\mathrm{H_4Y}$",
            r"$\mathrm{H_3Y^-}$",
            r"$\mathrm{H_2Y^{2-}}$",
            r"$\mathrm{HY^{3-}}$",
            r"$\mathrm{Y^{4-}}$",
        ),
        description="四質子配位劑，展示系統處理高元 (n ≥ 4) 多質子平衡與 Log-Sum-Exp 防溢位計算能力。",
    ),
}
