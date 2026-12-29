from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from schema import ClauseExtraction, SYSTEM_PROMPT  # noqa: E402

ROLES = [
    "软件研发工程师",
    "硬件测试工程师",
    "产品经理",
    "视觉设计师",
    "运营专员",
    "客户成功经理",
    "供应链专员",
    "财务会计",
    "行政人事专员",
    "数据分析师",
    "质量工程师",
    "技术支持顾问",
]

CITIES = ["上海", "深圳", "北京", "杭州", "苏州", "成都", "广州", "南京", "武汉", "西安", "合肥", "重庆"]

DEPARTMENTS = ["研发中心", "产品部", "交付部", "运营中心", "供应链中心", "综合管理部", "质量保障部", "商业化团队"]

CLAUSE_PREFIXES = [
    "【劳动合同摘录】",
    "【入职协议条款】",
    "【HR 录用通知书说明】",
    "【员工手册补充约定】",
    "【公司制度条款】",
    "",
]

CLAUSE_SUFFIXES = [
    "本条款自双方签字盖章之日起生效。",
    "本条款自入职之日起生效。",
    "双方应遵照国家劳动法律法规执行。",
    "本约定作为劳动合同附件具有同等效力。",
    "",
]


@dataclass(frozen=True)
class RawSample:
    sample_id: str
    scenario_group: str
    category: str
    input_text: str
    target: dict[str, Any]


def normalize_text(text: str) -> str:
    return re.sub(r"[\s，。、；：！？【】（）()\-—\"'‘’“”]", "", text).lower()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()[:16]


def _wrap(rng: random.Random, body: str) -> str:
    pre = rng.choice(CLAUSE_PREFIXES)
    suf = rng.choice(CLAUSE_SUFFIXES)
    parts = [p for p in (pre, body, suf) if p]
    return " ".join(parts) if pre == "" else f"{pre}{body}" + (f" {suf}" if suf else "")


def generate_candidates(seed: int = 20261229, target_count: int = 1080) -> list[RawSample]:
    """
    Generate >= target_count diverse, legally grounded synthetic Chinese labor-law clause
    extraction samples across all 8 categories (both compliant and non-compliant cases).
    Zero proprietary/company data — strictly derived from public PRC Labor Contract Law rules.
    """
    rng = random.Random(seed)
    samples: list[RawSample] = []
    idx = 0

    def add(group: str, category: str, body: str, target: dict[str, Any]) -> None:
        nonlocal idx
        idx += 1
        samples.append(
            RawSample(
                sample_id=f"CL-{idx:04d}",
                scenario_group=group,
                category=category,
                input_text=_wrap(rng, body),
                target=target,
            )
        )

    # ------------------------------------------------------------------
    # 1. 试用期 (Probation length, probation salary, notice, repeat probation)
    # ------------------------------------------------------------------
    probation_cases = [
        # (contract_desc, prob_months, limit_months, compliant, risk, limit_str, legal, rem)
        ("2个月固定期限劳动合同", 1, 0, False, "HIGH", "合同不满3个月不得约定试用期", "劳动合同法第十九条", "删除试用期条款，合同不满3个月不得约定试用期"),
        ("以完成年度巡检项目为期限的劳动合同", 1, 0, False, "HIGH", "以完成一定工作任务为期限不得约定试用期", "劳动合同法第十九条", "删除试用期条款，项目制合同不得设置试用期"),
        ("6个月固定期限劳动合同", 2, 1, False, "HIGH", "3个月以上不满1年不得超过1个月", "劳动合同法第十九条", "将试用期缩短至1个月以内"),
        ("9个月固定期限劳动合同", 3, 1, False, "HIGH", "3个月以上不满1年不得超过1个月", "劳动合同法第十九条", "将试用期压缩至不超过1个月"),
        ("6个月固定期限劳动合同", 1, 1, True, "COMPLIANT", "3个月以上不满1年不得超过1个月", "劳动合同法第十九条", "无需整改"),
        ("1年固定期限劳动合同", 3, 2, False, "HIGH", "1年以上不满3年不得超过2个月", "劳动合同法第十九条", "将试用期调整为不超过2个月"),
        ("2年固定期限劳动合同", 4, 2, False, "HIGH", "1年以上不满3年不得超过2个月", "劳动合同法第十九条", "将试用期缩短至2个月以内"),
        ("2年固定期限劳动合同", 2, 2, True, "COMPLIANT", "1年以上不满3年不得超过2个月", "劳动合同法第十九条", "无需整改"),
        ("3年固定期限劳动合同", 6, 6, True, "COMPLIANT", "3年以上固定期限不得超过6个月", "劳动合同法第十九条", "无需整改"),
        ("3年固定期限劳动合同", 9, 6, False, "HIGH", "3年以上固定期限不得超过6个月", "劳动合同法第十九条", "将试用期压降至不超过6个月，严禁变相延长"),
        ("无固定期限劳动合同", 6, 6, True, "COMPLIANT", "无固定期限合同试用期不得超过6个月", "劳动合同法第十九条", "无需整改"),
    ]
    for _ in range(14):
        for c_desc, p_m, lim_m, ok, risk, lim_s, law, rem in probation_cases:
            role = rng.choice(ROLES)
            city = rng.choice(CITIES)
            dept = rng.choice(DEPARTMENTS)
            sal = rng.choice([8000, 9500, 10000, 12000, 15000, 18000, 22000, 26000])
            body = f"{city}{dept}聘用{role}，签订{c_desc}，约定转正月薪{sal}元，其中试用期为{p_m}个月。"
            add(
                group=f"prob_len_{c_desc}_{p_m}_{ok}",
                category="试用期",
                body=body,
                target={
                    "category": "试用期",
                    "risk_level": risk,
                    "is_compliant": ok,
                    "statutory_limit": lim_s,
                    "contract_value": f"{c_desc}约定试用期{p_m}个月",
                    "legal_basis": law,
                    "remediation_action": rem,
                    "confidence": 0.96,
                },
            )

    # Probation salary & dismissal & repeat probation
    for _ in range(12):
        role = rng.choice(ROLES)
        sal = rng.choice([9000, 10000, 14000, 16000, 20000])
        pct = rng.choice([60, 65, 70, 75, 80, 85, 90])
        ok = pct >= 80
        add(
            group=f"prob_sal_{pct}_{ok}",
            category="试用期",
            body=f"入职{role}岗位，合同约定转正月薪{sal}元，试用期按转正工资的{pct}%（即{int(sal * pct / 100)}元）发放，且高于当地最低工资标准。",
            target={
                "category": "试用期",
                "risk_level": "COMPLIANT" if ok else "HIGH",
                "is_compliant": ok,
                "statutory_limit": "不得低于合同约定工资的80%且不低于当地最低工资",
                "contract_value": f"试用期按转正工资{pct}%发放",
                "legal_basis": "劳动合同法第二十条",
                "remediation_action": "无需整改" if ok else "将试用期工资上调至不低于转正工资的80%且不低于最低工资",
                "confidence": 0.95,
            },
        )
        notice_days = rng.choice([3, 15, 30])
        ok_n = notice_days <= 3
        add(
            group=f"prob_notice_{notice_days}_{ok_n}",
            category="试用期",
            body=f"{role}在试用期内若主动提出离职，须提前{notice_days}日提交书面辞职申请，否则扣发当月绩效。",
            target={
                "category": "试用期",
                "risk_level": "COMPLIANT" if ok_n else "MEDIUM",
                "is_compliant": ok_n,
                "statutory_limit": "试用期内员工提前3日通知即可解除",
                "contract_value": f"试用期离职须提前{notice_days}日通知",
                "legal_basis": "劳动合同法第三十七条",
                "remediation_action": "无需整改" if ok_n else "修改为试用期内提前3日通知即可解除，删除扣发绩效罚则",
                "confidence": 0.94,
            },
        )
        add(
            group=f"prob_repeat_{role[:2]}",
            category="试用期",
            body=f"员工原任{role}转正满一年后内部转岗，双方续签新合同并再次约定2个月试用期以考察新岗位胜任力。",
            target={
                "category": "试用期",
                "risk_level": "HIGH",
                "is_compliant": False,
                "statutory_limit": "同一用人单位与同一劳动者只能约定一次试用期",
                "contract_value": "内部转岗续签时二次约定2个月试用期",
                "legal_basis": "劳动合同法第十九条第二款",
                "remediation_action": "取消第二次试用期约定，可改为岗位考核期但不影响正式员工待遇",
                "confidence": 0.97,
            },
        )

    # ------------------------------------------------------------------
    # 2. 书面合同与双倍工资
    # ------------------------------------------------------------------
    for _ in range(28):
        role = rng.choice(ROLES)
        city = rng.choice(CITIES)
        dept = rng.choice(DEPARTMENTS)
        sign_days = rng.choice([7, 15, 25, 45, 90, 180, 400])
        if sign_days <= 30:
            ok, risk, lim, rem = True, "COMPLIANT", "自用工之日起1个月内订立书面合同", "无需整改"
        elif sign_days < 365:
            ok, risk, lim, rem = False, "HIGH", "超过1个月不满1年未签须支付二倍工资（最多11个月）", "立即补签书面劳动合同并核算未签期间双倍工资差额"
        else:
            ok, risk, lim, rem = False, "HIGH", "满1年未签视为已订立无固定期限劳动合同且须付11个月双倍工资差额", "立即与员工补签无固定期限劳动合同并依法处理双倍工资差额"
        add(
            group=f"written_contract_days_{sign_days}",
            category="书面合同与双倍工资",
            body=f"{city}{dept}新入职{role}，公司规定实际用工满{sign_days}日后再统一办理书面劳动合同签署手续。",
            target={
                "category": "书面合同与双倍工资",
                "risk_level": risk,
                "is_compliant": ok,
                "statutory_limit": lim,
                "contract_value": f"用工满{sign_days}日后签署书面合同",
                "legal_basis": "劳动合同法第十条、第十四条、第八十二条",
                "remediation_action": rem,
                "confidence": 0.96,
            },
        )

    for _ in range(20):
        role = rng.choice(ROLES)
        years = rng.choice([2, 3, 10, 12])
        if years >= 10:
            body = f"{role}已在本单位连续工作满{years}年，本次合同到期员工书面提出续订无固定期限劳动合同，公司以内部政策为由拒绝并要求仅签1年固定期。"
            lim = "连续工作满10年员工提出续订应当签无固定期限合同"
            val = f"连续工作{years}年拒绝签无固定期限合同"
            ok, risk, rem = False, "HIGH", "依法与员工订立无固定期限劳动合同"
        else:
            body = f"{role}已与本单位连续订立二次固定期限劳动合同，且无第三十九条/四十条过失情形，本次到期员工要求签无固定期限合同，公司同意签署。"
            lim = "连续订立二次固定期限合同且无过失情形应当签无固定期限合同"
            val = "二次固定期满依法同意签署无固定期限合同"
            ok, risk, rem = True, "COMPLIANT", "无需整改"
        add(
            group=f"open_term_{years}_{ok}",
            category="书面合同与双倍工资",
            body=body,
            target={
                "category": "书面合同与双倍工资",
                "risk_level": risk,
                "is_compliant": ok,
                "statutory_limit": lim,
                "contract_value": val,
                "legal_basis": "劳动合同法第十四条",
                "remediation_action": rem,
                "confidence": 0.95,
            },
        )

    # ------------------------------------------------------------------
    # 3. 解除与经济补偿
    # ------------------------------------------------------------------
    term_scenarios = [
        ("单位主动提出协商一致解除，约定不支付任何经济补偿", False, "HIGH", "单位提出协商解除须按工作年限支付N倍经济补偿", "劳动合同法第三十六条、第四十六条", "依法核算并支付N倍经济补偿金"),
        ("单位主动提出协商一致解除，按离职前12个月税前平均工资支付N倍经济补偿", True, "COMPLIANT", "单位提出协商解除须按前12个月税前均薪支付N", "劳动合同法第四十六条、第四十七条", "无需整改"),
        ("因员工严重违反经民主程序公示的考勤制度，依据第三十九条解除且无经济补偿", True, "COMPLIANT", "第三十九条过失性辞退无需支付经济补偿", "劳动合同法第三十九条", "无需整改"),
        ("因业务调整裁减岗位，未提前30日书面通知亦未支付1个月代通知金，直接通知当日离职仅付N", False, "HIGH", "非过失性解除未提前30日通知须额外支付1个月上月工资作为代通知金（N+1）", "劳动合同法第四十条", "补发1个月上月工资作为代通知金或提前30日书面通知"),
        ("以员工未完成工作交接为由暂扣离职证明，并延迟45日再办理社保和档案转移", False, "HIGH", "解除合同须同时出具离职证明并在15日内办理档案社保转移", "劳动合同法第五十条", "立即无条件出具离职证明并于15日内完成档案社保转移"),
        ("在职满3年4个月的员工被无理由单方辞退，公司仅愿支付1个月慰问金", False, "HIGH", "违法解除劳动合同须按经济补偿标准的二倍支付赔偿金（2N）", "劳动合同法第八十七条", "按2N标准（7个月工资）核算违法解除赔偿金或与员工合法协商"),
        ("固定期限合同到期，公司维持原薪资与岗位条件续签但员工主动拒绝，公司不支付经济补偿", True, "COMPLIANT", "单位维持或提高条件续签而员工拒绝的补偿为0", "劳动合同法第四十六条第五项", "无需整改"),
        ("固定期限合同到期，公司降薪20%要求续签被员工拒绝，公司称员工自愿离职不给补偿", False, "HIGH", "单位降低条件续签致合同终止须支付N倍经济补偿", "劳动合同法第四十六条第五项", "依法按N标准向员工支付终止劳动合同经济补偿金"),
    ]
    for _ in range(24):
        for desc, ok, risk, lim, law, rem in term_scenarios:
            role = rng.choice(ROLES)
            city = rng.choice(CITIES)
            dept = rng.choice(DEPARTMENTS)
            body = f"{city}{dept}{role}离职处理方案：{desc}。"
            add(
                group=f"term_{desc[:10]}_{ok}",
                category="解除与经济补偿",
                body=body,
                target={
                    "category": "解除与经济补偿",
                    "risk_level": risk,
                    "is_compliant": ok,
                    "statutory_limit": lim,
                    "contract_value": desc,
                    "legal_basis": law,
                    "remediation_action": rem,
                    "confidence": 0.95,
                },
            )

    # ------------------------------------------------------------------
    # 4. 工时与加班费
    # ------------------------------------------------------------------
    ot_cases = [
        ("法定节假日（国庆/春节）安排加班，一律安排等时长调休，不发加班工资", False, "HIGH", "法定节假日加班必须支付300%工资且不得以调休替代", "劳动法第四十四条第三项", "法定节假日加班必须按日工资300%支付加班费，不可用调休抵扣"),
        ("法定节假日安排值班加班，按不低于工资的300%另行支付加班费", True, "COMPLIANT", "法定节假日加班按300%支付且不可调休替代", "劳动法第四十四条第三项", "无需整改"),
        ("工作日延时加班按100%基础时薪核算，或强制折算调休不付150%加班费", False, "HIGH", "工作日延时加班须支付150%工资且不可用调休替代", "劳动法第四十四条第一项", "工作日延时加班按150%计薪发放，不得强制调休替代"),
        ("周末休息日安排加班，优先安排同等时间补休，无法补休的按200%支付加班费", True, "COMPLIANT", "休息日加班可安排补休，不能补休的支付200%工资", "劳动法第四十四条第二项", "无需整改"),
        ("标准工时制岗位实行大小周常态化排班，每月固定加班60小时且无审批上限", False, "HIGH", "标准工时每日不超8小时、每周不超40小时，每月加班累计不得超过36小时", "劳动法第三十六条、第四十一条", "压缩月度加班时长至36小时以内，足额核算休息日加班费或调休"),
        ("折算日工资与小时工资时，公司按每月30天作为月计薪天数计算加班基数", False, "MEDIUM", "法定月计薪天数为21.75天", "关于职工全年月平均工作时间和工资折算问题的通知", "将日工资折算分母由30天更正为法定21.75天"),
    ]
    for _ in range(28):
        for desc, ok, risk, lim, law, rem in ot_cases:
            role = rng.choice(ROLES)
            dept = rng.choice(DEPARTMENTS)
            body = f"针对{dept}标准工时制{role}，考勤薪酬制度约定：{desc}。"
            add(
                group=f"ot_{desc[:10]}_{ok}",
                category="工时与加班费",
                body=body,
                target={
                    "category": "工时与加班费",
                    "risk_level": risk,
                    "is_compliant": ok,
                    "statutory_limit": lim,
                    "contract_value": desc,
                    "legal_basis": law,
                    "remediation_action": rem,
                    "confidence": 0.96,
                },
            )

    # ------------------------------------------------------------------
    # 5. 年休假与医疗期
    # ------------------------------------------------------------------
    leave_cases = [
        ("仅按本单位司龄计算年假，员工此前在其他公司累计工作12年但入职不满1年，不给任何法定年假", False, "HIGH", "带薪年休假按累计社会工龄计算，满10年不满20年享10天", "职工带薪年休假条例第三条", "按累计社会工龄折算本年度剩余日历天对应法定年休假"),
        ("员工累计工作满12年，当年入职后按在职日历天折算享有10天/年基准的法定带薪年休假", True, "COMPLIANT", "累计工作满10年不满20年每年享10天带薪年休假", "职工带薪年休假条例第三条", "无需整改"),
        ("因项目繁忙公司统一安排员工未休当年法定年休假，年底自动清零作废且无经济补偿", False, "HIGH", "单位统筹未休年休假须按日工资300%折算（额外另补200%）", "职工带薪年休假条例第五条", "删除年底清零条款，对未休年假依法额外另补200%日工资"),
        ("员工累计工龄6年、本单位工作2年，因非因工生病住院请病假1个月，公司即以长期缺勤解除合同", False, "HIGH", "实际工作10年以下且本单位5年以下法定医疗期为3个月，医疗期内不得非过失辞退", "企业职工患病或非因工负伤医疗期规定第三条、劳动合同法第四十二条", "保障员工3个月法定医疗期及病假工资，不得在医疗期内违法解除"),
        ("员工累计工作满21年，享有每年15天法定带薪年休假，确因工作需要未休部分按日薪额外另补200%", True, "COMPLIANT", "累计工作满20年每年享15天年假，未休按300%折算（另补200%）", "职工带薪年休假条例第三条、第五条", "无需整改"),
    ]
    for _ in range(30):
        for desc, ok, risk, lim, law, rem in leave_cases:
            role = rng.choice(ROLES)
            dept = rng.choice(DEPARTMENTS)
            body = f"{dept}休假与病假管理细则（适用{role}）：{desc}。"
            add(
                group=f"leave_{desc[:10]}_{ok}",
                category="年休假与医疗期",
                body=body,
                target={
                    "category": "年休假与医疗期",
                    "risk_level": risk,
                    "is_compliant": ok,
                    "statutory_limit": lim,
                    "contract_value": desc,
                    "legal_basis": law,
                    "remediation_action": rem,
                    "confidence": 0.95,
                },
            )

    # ------------------------------------------------------------------
    # 6. 社保与入职合规
    # ------------------------------------------------------------------
    ss_cases = [
        ("试用期内不缴纳社会保险，待转正次月起再开始参保，试用期改为每月发放300元社保补贴", False, "HIGH", "用人单位须自用工之日起30日内依法足额缴纳社保，试用期同样须参保", "社会保险法第五十八条", "自入职30日内办理全员参保，停止以现金补贴替代社保"),
        ("员工自愿签署《放弃缴纳社保声明书》，由公司每月随工资折现发放，后续风险员工自负", False, "HIGH", "缴纳社保属法定义务，放弃社保协议自始无效", "社会保险法第五十八条、劳动合同法第三十八条", "作废放弃社保声明书并依法足额补缴社会保险"),
        ("要求员工入职时缴纳2000元工牌设备押金并暂扣身份证原件至转正归还", False, "HIGH", "严禁扣押居民身份证或其他证件，严禁以任何名义收取财物或担保", "劳动合同法第九条", "立即退还押金与身份证原件，删除入职收费与扣证条款"),
        ("公司要求固定坐班打卡并服从主管排班管理，但拒绝签劳动合同而仅签个体户承揽合作协议不缴社保", False, "HIGH", "具备人身与经济从属性的固定打卡用工构成事实劳动关系，严禁伪承揽逃避社保", "关于确立劳动关系有关事项的通知、社会保险法", "依法订立书面劳动合同并办理社会保险登记"),
        ("自入职起15日内依法为员工办理五险一金参保登记，缴费基数按实际工资如实申报，不收任何入职押金", True, "COMPLIANT", "自用工之日起30日内依法参保且不得收取入职押金", "社会保险法第五十八条、劳动合同法第九条", "无需整改"),
    ]
    for _ in range(30):
        for desc, ok, risk, lim, law, rem in ss_cases:
            role = rng.choice(ROLES)
            city = rng.choice(CITIES)
            dept = rng.choice(DEPARTMENTS)
            body = f"{city}{dept}新员工入职须知（{role}）：{desc}。"
            add(
                group=f"ss_{desc[:10]}_{ok}",
                category="社保与入职合规",
                body=body,
                target={
                    "category": "社保与入职合规",
                    "risk_level": risk,
                    "is_compliant": ok,
                    "statutory_limit": lim,
                    "contract_value": desc,
                    "legal_basis": law,
                    "remediation_action": rem,
                    "confidence": 0.97,
                },
            )

    # ------------------------------------------------------------------
    # 7. 竞业限制与服务期
    # ------------------------------------------------------------------
    nc_cases = [
        ("对所有基层普通岗位一刀切签订3年竞业限制协议，离职后不发补偿金，违约需赔10万元", False, "HIGH", "竞业限制仅限高管、高技及负保密义务人员，期限不得超过2年且须按月支付经济补偿", "劳动合同法第二十三条、第二十四条", "缩小适用范围至法定三类人员，期限压降至2年以内并约定按月支付不低于30%补偿金"),
        ("与核心研发人员签订12个月竞业限制协议，离职后按前12个月平均工资的35%按月支付补偿金", True, "COMPLIANT", "竞业期限不超过2年且按月支付不低于30%补偿金", "劳动合同法第二十四条、劳动争议司法解释（一）第三十六条", "无需整改"),
        ("未提供专项技术培训费用，但在合同中约定员工入职不满1年主动离职须向公司支付8000元违约金", False, "HIGH", "除专项培训服务期和竞业限制外，用人单位不得与劳动者约定由劳动者承担违约金", "劳动合同法第二十二条、第二十五条", "立即删除非法离职违约金条款"),
        ("公司出资12000元外派专项技术培训并约定24个月服务期，员工服务满18个月离职时要求按全额12000元赔付违约金", False, "HIGH", "服务期违约金不得超过服务期尚未履行部分所应分摊的培训费用（本例上限3000元）", "劳动合同法第二十二条", "将违约金按剩余6个月折算封顶为3000元"),
        ("公司出资20000元提供专项专业技术培训并约定20个月服务期，员工满10个月离职按未履行部分分摊赔付10000元", True, "COMPLIANT", "违约金不超过尚未履行服务期所应分摊的专项培训费", "劳动合同法第二十二条", "无需整改"),
        ("离职后公司连续4个月未发竞业限制补偿金，但仍发函禁止员工入职同行并索赔违约金", False, "HIGH", "因用人单位原因导致3个月未支付经济补偿，劳动者有权请求解除竞业限制约定", "劳动争议司法解释（一）第三十八条", "确认员工依法解除竞业限制的权利或立即足额补发补偿并协商"),
    ]
    for _ in range(28):
        for desc, ok, risk, lim, law, rem in nc_cases:
            role = rng.choice(ROLES)
            dept = rng.choice(DEPARTMENTS)
            body = f"{dept}保密与竞业补充协议（{role}）：{desc}。"
            add(
                group=f"nc_{desc[:10]}_{ok}",
                category="竞业限制与服务期",
                body=body,
                target={
                    "category": "竞业限制与服务期",
                    "risk_level": risk,
                    "is_compliant": ok,
                    "statutory_limit": lim,
                    "contract_value": desc,
                    "legal_basis": law,
                    "remediation_action": rem,
                    "confidence": 0.96,
                },
            )

    # ------------------------------------------------------------------
    # 8. 劳动争议与仲裁
    # ------------------------------------------------------------------
    arb_cases = [
        ("约定发生劳动争议必须先交公司内部申诉委员会终局裁决，放弃向劳动仲裁委申请仲裁的权利", False, "HIGH", "劳动争议仲裁为法定救济途径且不收费，剥夺仲裁权的格式条款无效", "劳动争议调解仲裁法第五条、第五十三条", "删除放弃仲裁权条款，明确双方有权依法申请劳动仲裁"),
        ("合同约定员工若追讨历史拖欠工资，必须在欠薪发生后30日内提出，逾期视为自动放弃全部债权", False, "HIGH", "一般仲裁时效为1年；劳动关系存续期间因拖欠劳动报酬发生争议的不受1年仲裁时效限制", "劳动争议调解仲裁法第二十七条", "删除30日失效条款，遵守法定仲裁时效及在职欠薪特别保护规定"),
        ("约定发生劳动争议时，双方可先行协商或调解，协商不成的依法向劳动合同履行地或用人单位所在地劳动仲裁委申请免费仲裁", True, "COMPLIANT", "劳动仲裁免费，一般时效1年，可向履行地或单位所在地仲裁委申请", "劳动争议调解仲裁法第二十一条、第二十七条、第五十三条", "无需整改"),
        ("制度规定员工向劳动监察投诉或申请劳动仲裁的，公司有权直接按严重违纪辞退并扣发年终奖", False, "HIGH", "依法维权属劳动者法定权利，以此辞退构成违法解除", "劳动合同法第四十八条、第八十七条、劳动争议调解仲裁法", "删除打击报复维权员工条款，保障正常争议救济渠道"),
    ]
    for _ in range(34):
        for desc, ok, risk, lim, law, rem in arb_cases:
            role = rng.choice(ROLES)
            city = rng.choice(CITIES)
            dept = rng.choice(DEPARTMENTS)
            body = f"{city}{dept}争议解决条款（适用{role}）：{desc}。"
            add(
                group=f"arb_{desc[:10]}_{ok}",
                category="劳动争议与仲裁",
                body=body,
                target={
                    "category": "劳动争议与仲裁",
                    "risk_level": risk,
                    "is_compliant": ok,
                    "statutory_limit": lim,
                    "contract_value": desc,
                    "legal_basis": law,
                    "remediation_action": rem,
                    "confidence": 0.96,
                },
            )

    rng.shuffle(samples)
    return samples[: max(target_count, len(samples))]


def build_validated_dataset(seed: int = 20261229, target_count: int = 1000) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_samples = generate_candidates(seed=seed, target_count=target_count + 200)
    seen_hashes: set[str] = set()
    validated: list[dict[str, Any]] = []
    rejected_validation = 0
    dedup_dropped = 0
    category_counts: dict[str, int] = {}

    for s in raw_samples:
        h = content_hash(s.input_text)
        if h in seen_hashes:
            dedup_dropped += 1
            continue
        try:
            model = ClauseExtraction.model_validate(s.target)
        except Exception:
            rejected_validation += 1
            continue
        seen_hashes.add(h)
        target_json = json.dumps(model.model_dump(), ensure_ascii=False)
        record = {
            "id": s.sample_id,
            "scenario_group": s.scenario_group,
            "content_hash": h,
            "category": model.category,
            "risk_level": model.risk_level,
            "is_compliant": model.is_compliant,
            "system": SYSTEM_PROMPT,
            "instruction": "请审查以下劳动合同或 HR 制度条款，输出结构化合规风控 JSON。",
            "input": s.input_text,
            "output": target_json,
            "target": model.model_dump(),
        }
        validated.append(record)
        category_counts[model.category] = category_counts.get(model.category, 0) + 1
        if len(validated) >= target_count:
            break

    stats = {
        "seed": seed,
        "raw_generated": len(raw_samples),
        "validated_unique": len(validated),
        "dedup_dropped": dedup_dropped,
        "rejected_validation": rejected_validation,
        "category_counts": category_counts,
        "compliant_count": sum(1 for r in validated if r["is_compliant"]),
        "non_compliant_count": sum(1 for r in validated if not r["is_compliant"]),
    }
    return validated, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize and Pydantic-validate labor clause extraction dataset.")
    parser.add_argument("--count", type=int, default=1000, help="Target unique validated sample count (default: 1000)")
    parser.add_argument("--seed", type=int, default=20261229, help="Random seed")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "all_validated.jsonl",
        help="Output JSONL path",
    )
    args = parser.parse_args()

    records, stats = build_validated_dataset(seed=args.seed, target_count=args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats_path = args.output.with_name("synthesis_stats.json")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Synthesized {stats['validated_unique']} unique Pydantic-validated samples -> {args.output}")
    print(f"     dedup_dropped={stats['dedup_dropped']}, rejected_validation={stats['rejected_validation']}")
    print(f"     compliant={stats['compliant_count']}, non_compliant={stats['non_compliant_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
