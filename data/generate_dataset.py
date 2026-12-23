#!/usr/bin/env python3
"""Deterministically generate ``data/dataset.jsonl`` for pii-bench.

Every value in this dataset is synthetic. All phone numbers, ID numbers, bank
cards, license plates and email addresses are fabricated with checksums that
satisfy the corresponding format rules, and the sentences are written from
templates. Re-running this script with the same ``SEED`` reproduces the file
byte for byte.

Usage:
    python data/generate_dataset.py [--output data/dataset.jsonl] [--seed 20261222]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

SEED = 20261222

ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
ID_CHECK_CODES = "10X98765432"
ID_AREA_CODES = (
    "110101", "110105", "110108", "310101", "310104", "310115", "440106", "440305",
    "330106", "330102", "320102", "320505", "510107", "510104", "420106", "420111",
    "610113", "610104", "370102", "370202", "500103", "500105", "120101", "120104",
    "210102", "210204", "220102", "230103", "350102", "350203", "360102", "410105",
    "430104", "450103", "520102", "530102", "540102", "620102", "630104", "640104",
    "650102", "150102", "140105", "130102", "340104",
)
PHONE_PREFIXES = (
    "130", "131", "132", "133", "135", "136", "137", "138", "139",
    "150", "151", "152", "153", "155", "156", "157", "158", "159",
    "166", "170", "171", "173", "175", "176", "177", "178",
    "180", "181", "182", "183", "185", "186", "187", "188", "189", "199",
)
BANK_BINS = ("622202", "622848", "621700", "622588", "621226", "622609", "622262", "621661")
EMAIL_LOCALS = (
    "zhangwei", "lisi", "wangfang", "chenjing", "liuyang", "zhaolei", "yangfan",
    "zhangmin", "wangwei", "lina", "liufang", "chenchen", "linfeng", "wangxiaoming",
    "liuyang2024", "chen_jing88", "zhaolei.cn", "hr.team", "service", "finance",
    "support", "billing", "admin", "contact", "kefu", "zhaopin", "wangfang_hr",
    "lina.dev", "zhangwei_88", "liuyang.work",
)
EMAIL_DOMAINS = (
    "example.com", "example.cn", "163.com", "126.com", "qq.com", "foxmail.com",
    "sina.com", "outlook.com",
)
PROVINCES = "京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼"
PLATE_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # no I / O
PLATE_ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789"

# Person / organization / location pools. Every entry was checked to be tagged
# nr / nt / ns by jieba 0.42.1 when segmented on its own.
NAMES = (
    "张三", "李四", "王小明", "王伟", "李娜", "张敏", "刘洋", "陈静", "杨帆", "赵磊",
    "王芳", "张伟", "刘芳", "陈晨", "林峰", "刘德华", "黄晓明", "周杰伦", "胡歌", "成龙",
    "马云", "马化腾", "雷军", "李彦宏", "丁磊", "张一鸣", "王健林", "董明珠", "任正非", "林晓东",
)
SCHOOLS = (
    "清华大学", "北京大学", "复旦大学", "浙江大学", "上海交通大学", "南京大学", "武汉大学",
    "中山大学",
)
BANKS = (
    "中国银行", "建设银行", "农业银行", "招商银行", "交通银行", "浦发银行", "中信银行",
    "兴业银行", "民生银行", "人民银行", "中国工商银行",
)
EMPLOYERS = BANKS + (
    "中国移动", "中国联通", "中国电信", "国家统计局", "财政部", "美团", "华为公司",
    "中国科学院", "中国社会科学院",
)
ORGS = SCHOOLS + EMPLOYERS
LOCATIONS = (
    "北京", "上海", "广州", "深圳", "杭州", "南京", "苏州", "成都", "武汉", "西安", "重庆",
    "天津", "长沙", "郑州", "青岛", "厦门", "宁波", "福州", "济南", "昆明", "哈尔滨", "沈阳",
    "长春", "太原", "南昌", "贵阳", "南宁", "兰州", "西宁", "乌鲁木齐", "呼和浩特", "香港",
    "澳门", "北京市", "上海市", "杭州市", "广东省", "浙江省", "江苏省", "四川省", "湖北省",
    "陕西省", "山东省", "河南省", "福建省", "湖南省", "安徽省", "辽宁省", "吉林省", "黑龙江省",
    "山西省", "河北省", "云南省", "贵州省", "广西", "内蒙古", "新疆", "西藏", "宁夏", "青海",
    "甘肃省", "海南省", "海淀区", "朝阳区", "浦东新区", "西湖区", "天河区", "南山区", "华东",
    "华北", "华南",
)

SLOT_TYPES = {
    "name": "person_name",
    "phone": "phone_cn",
    "email": "email",
    "id_card": "id_card_cn",
    "bank_card": "bank_card",
    "plate": "license_plate",
    "school": "organization",
    "bank_org": "organization",
    "employer": "organization",
    "org": "organization",
    "loc": "location",
}
# Slots whose values come from fixed pools instead of generated pools.
STATIC_POOLS = {
    "name": NAMES,
    "school": SCHOOLS,
    "bank_org": BANKS,
    "employer": EMPLOYERS,
    "org": ORGS,
    "loc": LOCATIONS,
}

# ---------------------------------------------------------------------------
# Value generators
# ---------------------------------------------------------------------------


def id_check_digit(first17: str) -> str:
    """Return the GB 11643 check character for a 17-digit ID prefix."""
    total = sum(int(char) * weight for char, weight in zip(first17, ID_WEIGHTS))
    return ID_CHECK_CODES[total % 11]


def luhn_check_digit(prefix: str) -> str:
    """Return the Luhn check digit that completes ``prefix``."""
    for digit in "0123456789":
        if _luhn_valid(prefix + digit):
            return digit
    raise AssertionError("unreachable")


def _luhn_valid(value: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(value)):
        digit = int(char)
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def make_phone(rng: random.Random) -> str:
    return rng.choice(PHONE_PREFIXES) + "".join(str(rng.randint(0, 9)) for _ in range(8))


def make_id_card(rng: random.Random) -> str:
    area = rng.choice(ID_AREA_CODES)
    year = rng.randint(1965, 2004)
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    seq = rng.randint(1, 999)
    first17 = f"{area}{year:04d}{month:02d}{day:02d}{seq:03d}"
    return first17 + id_check_digit(first17)


def make_bank_card(rng: random.Random) -> str:
    kind = rng.choice(("unionpay", "unionpay", "unionpay", "visa", "mastercard"))
    if kind == "unionpay":
        length = rng.choice((16, 17, 18, 19))
        prefix = rng.choice(BANK_BINS) + "".join(str(rng.randint(0, 9)) for _ in range(length - 7))
    elif kind == "visa":
        prefix = "4" + "".join(str(rng.randint(0, 9)) for _ in range(14))
    else:
        prefix = "5" + str(rng.randint(1, 5)) + "".join(str(rng.randint(0, 9)) for _ in range(13))
    return prefix + luhn_check_digit(prefix)


def make_plate(rng: random.Random) -> str:
    province = rng.choice(PROVINCES)
    letter = rng.choice(PLATE_LETTERS)
    if rng.random() < 0.35:  # new-energy plate: 8 characters
        body = rng.choice("DF") + "".join(str(rng.randint(0, 9)) for _ in range(5))
        return province + letter + body
    body = "".join(rng.choice(PLATE_ALNUM) for _ in range(4))
    final = rng.choice(PLATE_ALNUM) if rng.random() < 0.9 else rng.choice("学警")
    return province + letter + body + final


def make_email(rng: random.Random, used: set[str]) -> str:
    while True:
        local = rng.choice(EMAIL_LOCALS)
        if rng.random() < 0.5:
            local = f"{local}{rng.randint(1, 99)}"
        address = f"{local}@{rng.choice(EMAIL_DOMAINS)}"
        if address not in used:
            used.add(address)
            return address


def build_pools(rng: random.Random) -> dict[str, list[str]]:
    used_emails: set[str] = set()
    return {
        "phone_cn": [make_phone(rng) for _ in range(32)],
        "email": [make_email(rng, used_emails) for _ in range(32)],
        "id_card_cn": [make_id_card(rng) for _ in range(30)],
        "bank_card": [make_bank_card(rng) for _ in range(30)],
        "license_plate": [make_plate(rng) for _ in range(30)],
    }


# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

# (template, fixed_slots). A slot looks like {phone} or {name1}; the trailing
# digits only distinguish multiple slots of the same type inside one sample.
SINGLE_TEMPLATES: list[tuple[str, dict[str, tuple[str, str]]]] = [
    # phone_cn
    ("我的手机号是{phone}，麻烦回电确认一下。", {}),
    ("客服工单：客户反馈无法登录，联系电话 {phone}。", {}),
    ("【快递】您的包裹已到驿站，有问题请联系{phone}。", {}),
    ("{phone} 这个号码一直打不通，麻烦核实一下。", {}),
    ("请把验证码发到{phone}，谢谢。", {}),
    # email
    ("简历请投递至 {email}，邮件主题注明应聘岗位。", {}),
    ("我的邮箱是 {email}，发票开好后发我一份。", {}),
    ("工单记录：用户邮箱 {email}，注册后一直收不到验证邮件。", {}),
    ("如需对账，请将账单发送至{email}。", {}),
    ("{email} 这个邮箱已经停用了，请更换。", {}),
    # id_card_cn
    ("办理入职需要提供身份证号 {id_card}，用于社保登记。", {}),
    ("实名认证信息：姓名已核对，身份证号：{id_card}。", {}),
    ("工单：用户上传的身份证号码 {id_card} 校验不通过，请重新提交。", {}),
    ("身份证号{id_card}，有效期至2030年5月。", {}),
    ("请核对身份证号 {id_card} 是否填写正确。", {}),
    ("入住登记需要身份证号 {id_card}，前台已复印留存。", {}),
    ("银行开户资料：身份证 {id_card}，本人已签字确认。", {}),
    # bank_card
    ("工资卡号：{bank_card}，请核对后打款。", {}),
    ("退款请打到这张卡：{bank_card}。", {}),
    ("银行卡号 {bank_card} 的持卡人信息需要更新，请尽快处理。", {}),
    ("报销打款账户：{bank_card}。", {}),
    ("客户提供的收款卡号是 {bank_card}，财务已复核。", {}),
    ("这张卡的卡号是 {bank_card}，额度已经调整。", {}),
    ("分期还款请转入 {bank_card}，备注写明期数。", {}),
    # license_plate
    ("我的车停在B区，车牌号 {plate}，麻烦挪一下车。", {}),
    ("停车场登记：车牌 {plate}，入场时间上午十点。", {}),
    ("保安说{plate}挡在消防通道了，请尽快移走。", {}),
    ("月租车位绑定车牌：{plate}。", {}),
    ("这辆 {plate} 已经连续三天停在同一个位置。", {}),
    ("小区门禁登记：车牌 {plate}，请开通通行权限。", {}),
    ("车辆年检提醒：{plate} 的年检将在下个月到期。", {}),
    # person_name
    ("项目负责人是{name}，有问题可以直接找他。", {}),
    ("请把这份材料转交给{name}。", {}),
    ("简历筛选通过：{name}，应聘后端开发工程师。", {}),
    ("{name}今天请假一天，工作已交接给同事。", {}),
    ("会议纪要：由{name}跟进客户反馈问题。", {}),
    # organization
    ("我毕业于{school}，专业是计算机科学与技术。", {}),
    ("本次培训由{org}主办，地点另行通知。", {}),
    ("他的社保一直由{employer}代缴。", {}),
    ("请把发票抬头开成{org}。", {}),
    ("这份证明需要{org}盖章后才能生效。", {}),
    ("我们和{org}签了三年的技术服务合同。", {}),
    # location
    ("我下个月要去{loc}出差，帮我订一间酒店。", {}),
    ("请把会议地点改到{loc}。", {}),
    ("{loc}这边的仓库已经满了，需要临时租用新仓。", {}),
    ("他老家在{loc}，春节准备回去。", {}),
    ("这批货先发到{loc}，剩下的下周再发。", {}),
]

MULTI_TEMPLATES: list[tuple[str, dict[str, tuple[str, str]]]] = [
    ("客户{name}来电反馈订单异常，联系电话{phone}，邮箱 {email}。", {}),
    ("工单记录：用户{name}，手机号{phone}，所在城市{loc}。", {}),
    ("请{name}核对一下，回电号码{phone}，谢谢。", {}),
    ("用户反映银行卡号 {bank_card} 扣款失败，联系人{name}，电话{phone}。", {}),
    ("客户{name}（电话{phone}）要求把发票寄到{loc}。", {}),
    ("已登记{name}的邮箱 {email} 和手机{phone}，稍后发送确认函。", {}),
    ("{name}，电话{phone}，邮箱 {email}", {}),
    ("联系人：{name}；电话：{phone}；邮箱：{email}；地址：{loc}。", {}),
    ("客户{name}的身份证号是 {id_card}，手机号{phone}，请尽快完成实名审核。", {}),
    ("姓名：{name}，电话：{phone}，邮箱：{email}。", {}),
    ("候选人{name}毕业于{school}，目前在{loc}工作，联系电话{phone}。", {}),
    ("{name} | 电话：{phone} | 邮箱：{email}", {}),
    ("推荐人{name}，任职于{org}，手机{phone}。", {}),
    ("甲方（{org}）委托乙方{name}办理相关业务，联系邮箱 {email}。", {}),
    ("本合同由{org}与{name}签订，履行地点为{loc}。", {}),
    ("乙方联系人：{name}，联系电话：{phone}，通讯地址：{loc}。", {}),
    ("签约主体：{org}；法定代表人：{name}；联系电话：{phone}。", {}),
    ("付款账户：户名{name}，卡号{bank_card}，开户行{bank_org}。", {}),
    ("{name}，我手机快没电了，有事打{phone}，或者发邮件到 {email}。", {}),
    ("我明天从{loc1}飞{loc2}，把{name}的电话{phone}发我一下。", {}),
    ("刚收到短信，{plate}的停车费还没交，车主好像是{name}。", {}),
    ("帮我把 {email} 和 {phone} 更新到通讯录，备注写{name}。", {}),
    ("你在{loc}吗？{name}说今天下午过来找你，电话{phone}。", {}),
    ("收件人{name}，手机{phone}，寄往{loc}。", {}),
    ("寄件人{name}从{loc1}寄往{loc2}，联系电话{phone}。", {}),
    ("投保人{name}，身份证号 {id_card}，银行卡号 {bank_card}，联系电话{phone}。", {}),
    ("理赔申请：被保险人{name}，就诊地点{loc}，回访电话{phone}。", {}),
    ("账户持有人{name}，卡号{bank_card}，开户网点在{loc}。", {}),
    ("参会人员：{name1}、{name2}、{name3}，会议地点{loc}。", {}),
    ("{loc1}到{loc2}的差旅报销已提交，审批人是{name}。", {}),
    ("客户{name1}和{name2}都住在{loc}，电话分别是{phone1}和{phone2}。", {}),
    ("请核对两个车牌：{plate1} 和 {plate2}，都是{name}名下的。", {}),
    ("订单联系人{name1}（{phone1}）和{name2}（{phone2}）。", {}),
    ("我是{name}，再说一遍，我叫{name}，电话{phone}，电话是{phone}。", {}),
    ("发到 {email} 就行，记住是 {email}。", {}),
    ("{name}{phone}", {}),
    ("请把资料发给{name}，邮箱是 {email}。", {}),
    ("备用联系方式（{phone}），工作日接听。", {}),
    ("【{name}】已提交工单，手机{phone}。", {}),
    ("{loc1}、{loc2}和{loc3}三个城市都有我们的仓库，负责人是{name}。", {}),
    ("发票抬头：{org}，税号已备案，收件邮箱 {email}。", {}),
    ("请{name1}和{name2}把身份证号 {id_card1}、{id_card2} 发给我。", {}),
    ("客户{name}的邮箱是 {email}，请把合同和发票都发过去。", {}),
    ("新员工{name}的入职材料：身份证号 {id_card}，银行卡号 {bank_card}，手机{phone}。", {}),
    ("请把{plate}的违章记录和车主{name}的联系电话{phone}发给我。", {}),
    ("我昨天在{loc}丢了钱包，里面有身份证 {id_card} 和银行卡 {bank_card}。", {}),
    ("发货联系人改成{name}，电话{phone}，地址还是{loc}。", {}),
    ("这封邮件抄送给{name}（{email}）和{org}的对接人。", {}),
    # Hard cases: email glued to Chinese characters (the \b boundary in the
    # email regex does not fire between a CJK character and an ASCII letter).
    ("请把简历发到{email}谢谢，注明应聘岗位。", {}),
    ("资料已经发送至{email}，请查收。", {}),
    ("请把{name}的邮箱{email}更新到系统里。", {}),
    ("入住登记需要身份证号 {id_card}，联系电话{phone}。", {}),
    ("请把{name}的身份证号 {id_card} 和手机号{phone}补充到档案里。", {}),
    ("开户需要身份证 {id_card} 和银行卡 {bank_card}。", {}),
    ("停车场月卡续费：车牌 {plate}，车主{name}，电话{phone}。", {}),
    ("交警通知：{plate}在{loc}有违章，请联系车主{name}。", {}),
    # Hard cases: real organizations / places that jieba does not tag as nt/ns.
    ("工资卡是{org}发的，卡号 {bank_card}。", {"org": ("organization", "工商银行")}),
    ("他在{org}办理了贷款，手机号 {phone}。", {"org": ("organization", "平安银行")}),
    ("我投了{org}的简历，邮箱是 {email}，麻烦看一下。", {"org": ("organization", "字节跳动")}),
    ("支付宝账号：{email}，直接转账就行。", {}),
    ("籍贯：{loc}，现居住地：{loc2}，联系电话：{phone}。", {}),
    ("我下周要去{loc}出差，有急事打{phone}。", {"loc": ("location", "石家庄")}),
]

NEGATIVE_TEXTS: list[str] = [
    # Plain sentences without PII (may still trigger jieba false positives).
    "这个版本预计周五上线，测试报告已经发到群里了。",
    "会议改到明天下午三点，地点在二楼会议室。",
    "请财务部同事核对一下本月报销单，有问题在群里说。",
    "系统日志显示接口在凌晨两点出现过一次超时，已自动重试。",
    "上季度客户满意度调查已经结束，结果下周公布。",
    "本次更新修复了三个已知问题，并优化了页面加载速度。",
    "如果验证码收不到，可以先检查短信拦截记录。",
    "报销金额为 1280 元，超出标准的部分需要说明原因。",
    "这个需求优先级不高，可以排到下个迭代再做。",
    "文档已经上传到共享目录，大家有空帮忙看一下格式。",
    "今天的培训改成了线上直播，链接稍后发到群里。",
    "服务器磁盘空间不足，运维同事正在清理临时文件。",
    "这份合同的付款方式是分三期，每期在月底前支付。",
    "客户反馈说新版本的导出功能比之前快了很多。",
    "请大家在周五下班前填好考勤表，谢谢配合。",
    "测试环境的数据已经重置，之前的问题应该复现不了了。",
    "快递显示明天上午派送，家里记得留人签收。",
    "这次团建定在周六，想参加的同事在表格里报名。",
    "代码评审意见已经写在合并请求里了，麻烦抽空处理。",
    "新版本安装包已经重新打包，稍后同步到下载页面。",
    # Numeric strings that are not phone numbers.
    "订单编号：20231215001，请在七天内完成支付。",
    "物流单号 12345678901，预计明天到达。",
    "内部工单号 10086123456，已转交二线处理。",
    "发票代码 044031900111，请核对。",
    "验证码 1381234567，五分钟内有效。",
    "序列号 138123456789，请妥善保管。",
    "批次号 8613812345678，共 200 件。",
    "产品型号 A13812345678B，已停产。",
    # Email-like strings that are not valid email addresses.
    "用户填写的邮箱 zhangsan#example.com 格式不正确，请重新输入。",
    "测试邮箱 test@localhost 无法接收外部邮件。",
    # Dates, amounts, versions, IPs, URLs.
    "合同签署日期为 2024年3月8日，有效期三年。",
    "付款金额 ¥12,800.00，请于月底前结清。",
    "2023-12-15 14:30 的会议已取消，请知悉。",
    "当前版本 v2.3.1 修复了若干兼容性问题。",
    "服务器地址 192.168.1.100，端口 8080。",
    "官网链接 https://example.com/docs?id=12345 可以查看详细说明。",
    "体温 36.5 度，血压 120/80，一切正常。",
    "汇率按 7.12 计算，手续费另计。",
    # License-plate-like strings with invalid format.
    "车牌 京A1234 格式不完整，请重新填写。",
    "临时车牌 京I12345 无法识别。",
    "编号 京A1234567 的申请材料已退回。",
    "编号 A12345 的申请已受理。",
    "沪O12345 是测试用的假车牌。",
]

INVALID_ID_TEXTS_ORDER = (
    "wrong_check",
    "short",
    "old_15",
    "bad_month",
    "wrong_x",
)
INVALID_BANK_TEXTS_ORDER = (
    "wrong_luhn",
    "old_15",
    "wrong_prefix",
    "too_long",
    "luhn_ok_wrong_prefix",
)


def build_negative_samples(rng: random.Random) -> list[tuple[str, list[dict[str, str]]]]:
    """Build negative samples, including checksum-invalid PII-like strings."""
    samples: list[tuple[str, list[dict[str, str]]]] = [(text, []) for text in NEGATIVE_TEXTS]

    # Invalid ID cards: right shape, wrong checksum / wrong format.
    valid = make_id_card(rng)
    wrong_check = valid[:-1] + ("0" if valid[-1] != "0" else "1")
    short_id = valid[:17]
    wrong_x = None
    for area in ID_AREA_CODES:
        for year in range(1980, 1995):
            for seq in range(1, 60):
                first17 = f"{area}{year:04d}0615{seq:03d}"
                if id_check_digit(first17) == "X":
                    wrong_x = first17 + "0"
                    break
            if wrong_x is not None:
                break
        if wrong_x is not None:
            break
    assert wrong_x is not None
    id_texts = {
        "wrong_check": f"工单里填的身份证号 {wrong_check} 系统提示校验不通过。",
        "short": f"身份证号 {short_id} 少了一位，请补充完整。",
        "old_15": "老版身份证号 110101900307123 已经升级为十八位。",
        "bad_month": "测试数据：110101199013071234（月份不合法）。",
        "wrong_x": f"身份证号 {wrong_x} 的校验位似乎不对，请重新核对。",
    }
    samples.extend((id_texts[key], []) for key in INVALID_ID_TEXTS_ORDER)

    # Invalid bank cards: right shape, wrong Luhn / wrong length / wrong prefix.
    valid_card = make_bank_card(rng)
    wrong_luhn = valid_card[:-1] + str((int(valid_card[-1]) + 1) % 10)
    wrong_prefix_luhn_ok = "123456781234567" + luhn_check_digit("123456781234567")
    bank_texts = {
        "wrong_luhn": f"客户填的卡号 {wrong_luhn} 系统提示无效，请核对后重新提交。",
        "old_15": "旧卡号 622202123456789 已经停用。",
        "wrong_prefix": "储值卡号 1234567890123456 暂不支持绑定。",
        "too_long": "卡号 62220212345678901234 超过长度限制。",
        "luhn_ok_wrong_prefix": f"卡号 {wrong_prefix_luhn_ok} 校验通过但前缀不符合规则。",
    }
    samples.extend((bank_texts[key], []) for key in INVALID_BANK_TEXTS_ORDER)

    return samples


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _slot_base(slot: str) -> str:
    return slot.rstrip("0123456789")


def _slot_type(slot: str) -> str:
    return SLOT_TYPES[_slot_base(slot)]


def _slot_pool(slot: str, pools: dict[str, list[str]]) -> list[str]:
    base = _slot_base(slot)
    if base in STATIC_POOLS:
        return list(STATIC_POOLS[base])
    return pools[SLOT_TYPES[base]]


def _compatible(value: str, chosen: list[str]) -> bool:
    return all(value != other and value not in other and other not in value for other in chosen)


def fill_template(
    template: str,
    fixed: dict[str, tuple[str, str]],
    rng: random.Random,
    pools: dict[str, list[str]],
) -> tuple[str, list[dict[str, str]]]:
    """Fill a template with pool values and return (text, gold entities)."""
    text = template
    chosen: list[str] = []
    entities: list[dict[str, str]] = []
    seen_slots: list[str] = []
    for slot in re.findall(r"\{(\w+)\}", template):
        if slot in seen_slots:
            continue
        seen_slots.append(slot)
        if slot in fixed:
            entity_type, value = fixed[slot]
        else:
            entity_type = _slot_type(slot)
            pool = _slot_pool(slot, pools)
            value = rng.choice(pool)
            for _ in range(500):
                if _compatible(value, chosen):
                    break
                value = rng.choice(pool)
            else:  # pragma: no cover - pools are large enough
                raise RuntimeError(f"could not find a compatible value for slot {slot}")
        chosen.append(value)
        if all(entity["value"] != value for entity in entities):
            entities.append({"type": entity_type, "value": value})
        text = text.replace("{" + slot + "}", value)
    return text, entities


def build_samples(seed: int = SEED) -> list[dict[str, Any]]:
    """Build the full shuffled dataset with stable ids ``s001`` ..."""
    rng = random.Random(seed)
    pools = build_pools(rng)

    raw: list[tuple[str, list[dict[str, str]]]] = []
    for template, fixed in SINGLE_TEMPLATES:
        raw.append(fill_template(template, fixed, rng, pools))
    for template, fixed in MULTI_TEMPLATES:
        raw.append(fill_template(template, fixed, rng, pools))
    raw.extend(build_negative_samples(rng))

    rng.shuffle(raw)
    return [
        {"id": f"s{index:03d}", "text": text, "entities": entities}
        for index, (text, entities) in enumerate(raw, start=1)
    ]


def render_dataset(seed: int = SEED) -> str:
    """Serialize the dataset to UTF-8 JSONL text."""
    lines = [
        json.dumps(sample, ensure_ascii=False)
        for sample in build_samples(seed)
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the pii-bench dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset.jsonl",
        help="output JSONL path (default: data/dataset.jsonl next to this script)",
    )
    parser.add_argument("--seed", type=int, default=SEED, help=f"random seed (default: {SEED})")
    args = parser.parse_args(argv)

    content = render_dataset(args.seed)
    args.output.write_text(content, encoding="utf-8", newline="\n")
    print(f"wrote {args.output} ({content.count(chr(10))} samples, seed={args.seed})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
