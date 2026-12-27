"""A new stage's name and picture for the stage select screen, in the form the doa4mods plugin loads
(card = in doa4lr.ini): one 512 x 128 image of palette numbers, the picture's 256 colours, the name's.
The mod manager and the Blender plugin both use this file. Only numpy is needed.

The letters are Inter's (Copyright 2016 The Inter Project Authors, https://github.com/rsms/inter,
SIL Open Font License 1.1), drawn once as small pictures."""
import base64
import unicodedata
import zlib

import numpy as np

PIC_W, PIC_H, NAME_W, NAME_H = 160, 96, 393, 32
SIZE = 4 + 512 * 128 + 2048
_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;!?\'"&-+/()#*%\xc0\xc1\xc2\xc3\xc4\xc5\xc6\xc7\xc8\xc9\xca\xcb\xcc\xcd\xce\xcf\xd1\xd2\xd3\xd4\xd5\xd6\xd8\xd9\xda\xdb\xdc\xdf'
_WIDTH = [20, 18, 20, 19, 17, 16, 20, 20, 13, 16, 19, 16, 24, 20, 20, 17, 21, 18, 18, 18, 19, 20, 27, 19, 20, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 9, 9, 9, 9, 10, 15, 10, 15, 18, 18, 17, 11, 12, 12, 18, 18, 26, 20, 20, 20, 20, 20, 20, 26, 20, 17, 17, 17, 17, 13, 13, 13, 13, 20, 20, 20, 20, 20, 20, 20, 19, 19, 19, 19, 18]
_CELLS = (
    'c-rk-eQab`b-(jrdpx!`lijr4w7cHHiI70edSLfIl-TL63Q{7*L_jN5bj%-Jg+IVf|Ebhc#@klHG{BhtK}l&dZYrQ%+Sq)kL^0{?QmJYS&3HqVAP~&%CWIx~'
    '?5w}%^PQfr``(+GH_m$9Qi$ei{NC}I_wL6z=l<@w=bka9SKbgM3X3kCt|^g$Wg#NPuOFB1C#vDHP@&h}-`KUv;<`(1@a+h^#P_8ugH8(Xxo!D6w}Y2KpzF+5'
    'A53$1empMCgv+aLjiXLNi2LBV_KqEGgi7bzdN2U99b^vX_}&jwneCq5-+*Nhl9r5HgGpD_YE1#y(8wZIXB^>8%njezt;R4cC^b<LOK#?0r27GwE>Ufvk{Ib|'
    'gWD&A9)g8@osGY!4Wh|Sd*(Q$mRv7B*VeHJtWS7D&@$X~No(f0irRFcI%p?que_nk(W+;HQx=>f3e^WLe7Gj&{p&A>o}IlpP#yrC5pj9$h?87mQ~ub6{%c9L'
    'K5nSr!GB^fl|`F;_je;dnxqDoAG9mOkY|o%og4QxZZAF8*0FfiEG@KmVPeZtGaG8j+x=q7(brP<zSL9u8?oG-a;ZtVhsNmBwe*#n$=zL+`;|DIl<E>@Ea873'
    '@*8|RNiB~h=@V4$m~^T8ZO0O!)|$GNleWt6DZP);r%MTqb$)gC+vRrp^r@~b-u3qGD^p922gmH4iLs6m-{rNYUxiO3+gWe^gNIB<tzi_%K^96FYh{Z0V{dAC'
    'GT~l*Lb957hp(K|RPOI8Eb2~(pJCyK-~UjDDFv3usesx}bd_$JFgAmD7WceG+mK4+oxjh*OW9E-O?T?{+igpCov{5p_`X2XYZvr>i`C_xsL-sHHL23owZ}Si'
    'f@I3_3%fR20Cw(U0N{LqIfu*8d_-CBZ{lfVX)1>ul*1+a%q99By{|NVH7OgAbzzx2dRy`YzkAv6W0UAUkw0}CJ5gRuSe|DMe+uA*gk`-Tn*#t^h;HK!zzwan'
    'T){<-{J0R*uvy#$48xi+<JfE*HfaT{nNXQLNB+0KFK@~aud)C_dF|d?%J53k*cK*bp=QbS5kuX}CH4c;t{5H!XiTciei{r)L$t<+9tY<$^nQgeLu{Y1GW=~9'
    '{l{qO9wGUp#qaHd6n^-tigtyDYmQfJE7s2pqT)It=B2D}ZFy!wq)KCppp5FN4wbKVGNK|&QG3fj_~;@@Z_}^Ky-`bxYC#8ZkLT(-h-E$i@PrKG7|68eo>paZ'
    'iRC%VY9!l-LnFSIi0`TqbH!0>C8X)3w3P+hBdKkg1&9yLup0PsZ%b?BUqwnJv!wAg$CWp6q#|?h4Qhn?g%wWWNEXqgk?05Xutwn`?mf^B`pMSGrb&%zrblRC'
    '32DnQcF?>j2X7op;(ca`BleyluTXl!{mKwAWu!tU7?uk)+8^Qf7isi!d|BES`-1b`Vh3x~%o^=>WK)z|qYpBta&zzHu2h%SJwG&LH&4M-8LHNehKluDEsu0!'
    '=Vm|Xh`L&^%LuSx{U^pU9;b_^%RN!BVRkoQmxY=KxT4$3azkLCcCJ7sV2*?H9hQ3x>MJESpd75MtUN88m6bXB%w<0)zvG+GSV^^jat1CKKPcB(fDFp?E`u`F'
    'R3=l7!PWW4$+*L1xb`d$i&%d{>OfWe{U_NNS60f-%F42TP=qo=R9}IYhAOQE32J-+zndbQUMD=p`X0s37sR6KkFp~BtdS1G)en(=s0D0-!A$Wm20uU^kKwrN'
    '#oxj8EYo!P$vYMEs~=)Xbpho(d~u1w0UWf-?F>>qxSag4i;Hb#ykS>>m{@zfNguN8&sFj?cjGlvnnpqD^qFz&tO%kqjw-=q9ni>F+U12{hZX!3PtvD82{imx'
    'l`nQOA}dAs_SaPHE&t%7C<+E;PnUb6xCb`{%A@eYr!|gIsK_cxPfd{2hhZmytL~hz-bxy`*60H45LD=yMIR^&7Po+MnykhHWrsip1<0UG?}|Twt>tV@M@h~_'
    'c*GoLcqY~nVr5X}gN#vP8NNY<31!H=!2R|*&6o3t)62a6PV#toRA~)G;zJvT--+?Ca~0`c6xn^SW!0S$>lP<<X~(llH}(^u&iCP1qVyL1$L>uRP#(eNmmCt*'
    'G+*-6QnqR`JHeLRPu)Gh^G2mwS~kUH@ngg@D$EV-px$R~&vGjLASw=doioFbQ{#`r<8~fpox@haC1(;xRSQsg2SX6ccF_M%jFF!~+0*4-sH0vFUJsP}uw9KU'
    'j>Em;w$W3CI`xUfTX2*WCj)99PLvm^0%D&B%62dwC?99s_dxj?swNIg49c(Jl|Wfq%cFStxf!f7P5l{kSC|a428ej;xrDV0|2T)m)ThW~r%kZ|i4aK0voXX|'
    'iE1Af%8o9JKsrjz#9q?wWg8@!Sp~C{nA56S#I$Q*S3Co4vR9)^%S@9xvgqIIP#uR7I`tm=3w-$oHp3>o6(cPVz=AK}suuZ_y1|>SJj*me9w;~~1?OoRRsp`k'
    'PgYEE))dZLw_!v5kRU1qTZO9S6)Wm;SRRgh!74Z-uEp9e7VI(tY*_!vHOm_U%APLwLJhEgadV)Yb+FMJ0#cXqP21BUS_1QImMdS;7spZB9mC;g!e>6XD<~g@'
    '4buY3xdsYwTR?dRS0F+$t|?@@Ns<`k%0}&~z`~jF*5P(gMn^V<6NE=rHOHEWcNxYVoNnUrhRSspZ;`fj@ap{@?H+H8%R7Ec4wdws(q{Dc5^`we!ETy#9>EdP'
    'A4+lAZU|k(Le6noCJQys_WS8Ayks|cfxn}?-iF4C`Ul8C$~pq0i`Gr0FQd3A`#KBY;>4!O+NqUw26f^EQ8Vx>s==%iQ(ng9^}&W!aGbw<%VWuXg7QyrX&mQ;'
    ')ar6CR0KZqdIsFWk`ozIto5<Q5sRr2_kc%UELA&))Ba2#D96QoJWzfS`59+|L3yoIVK|eTXx(-}xx`pO>w|6_$?JkIBz()YAC$>g2$id%hba6rENF{^x`)Nq'
    'HjCEE3hV@9<3?5LVT{fI?4m5dh|`ZPu)sbB;++(nFMly%C)6rm|20yov-P)wasewFfE{=0;nIM(lcBkl*%Sx2*o1cX;<mavFUvF>HtRe&&5xIz>t*LEO~vom'
    'N|$+BLBkxkQw!VH-Um@baDGCLGLV-RREWDggTk>2F1d#+`vPTW6s8%JJzegFDlQOpbD)f@aTy0<?lIOA`t;Ahe;XH?Z0F-_WxDOpIb&lMzL0v8Ze}3}lwXF1'
    'X$9pGn2o~|0?NOHvxY!fTFW&(xA=g%JFCL_UD~+NuKM4T!Jte=m0|VZJjhih8aO-U?91-LhN0x{jd;}DgkYYBG3X90i;iFWJNb9=HZV4zv7o_<W=dx(Pt#uo'
    '2@pomCi_}E<w4RZuhug4!o?Ot7kllnWDCl4Xl9C4nTI#z)J+cF20oKJ`<MK7;g!U2-96mf4oO@hh@xA$raZ&5-p8Z$B?iv*>(`SAF0(E~S(R%zr-QK@DBqZI'
    '5(LVgF84y^E)sRqpgbURi#AH^^l?vLnY58!Z~D=y*)p7_JVRlvX}j<RfpWPWlrJH^l()til-Cg`s1|9Bo<Z9`^C_|hv4|YI>dtkM8ihJ_+tv=sXq_opp2Dy-'
    '43p)xV>*JoHJ%Bui^zS#q9(*dd>C_7{op0BFgo1lM~=huzgZ$34nyM;c6JnGntm9?G0pR<{^tPx@Wq|v1pLvgJM~IV`!NSfwPNm|!?HJ@Iddk(#~I^|u`%|p'
    'Q?BEl;cAyw>En+nlkyxJ#?C@gmWe<LB^2j?KJmmA^Q6YU87p|*%H9pkZtiB%yMQtziZuphPnUb3(i=?OG$>~ULW>Prez}_Y`2q>A4U|a}6s0?NE~&#=m1oen'
    'wlzNUOb{qTQ%u7H<tVJBor40(Nn8!uKv`qTeo!XXkLCR7Nj2pTP-b|kiq|s-YeR5Kr&Jnj9ztI9NXB^4bOYsk;6-t!4?Z9fiFG5O9DWZj<~8C}C2C<EWs<>v'
    '78yq=rfef50pSaJp(EmqQ)VMdJ)ux+#n^x@DWiPJhTPRS5PmHJziZM%^{L3eyqe;1o!8w&5GBjjl=3odJc;E{bS>d-dyQY^cz+^*u^T9_MPc)nL3wn?><N^^'
    'WoMGzi|?N+5M-%Wn(XwHD}FEO>iqo2Ng@lTe?I4K2YsG0dLIJHusy*__JQ&U{1z-ID5E7EYx9)#pwI6q*T3n)M6@U~r2~}N4`lV`>l1ZcnrE5{vKkvUA-j&p'
    'WE&djDc=KbUdk|aoHqAx!}S(c#f^{4L>iW8Z4PDlZnogQ&;OH+kOak)aq(;SE>PHi2v@S(dT=;rB+}1#$N8DMI+AfjSKw9rv{zAFM1Psa7>4G#FY~^j8+DGO'
    'TtPh4)aT|4s^DVnf5lUVL>#_#tDZ9DE$zuuj+P}FWW57^iuUJA62ADVvS??}C451BZ4Y12ML>DS<X9ITD4SfRuo+fRHl>~R@P(vW(5m;>-?HHgImdh7L+m~H'
    'KsgJn>{;E2ugX6Bd6<pBKge8+!;59bG3zo#^_0sCUwGZKm@J!o8uzzX3b3LGNUH{WWVyP}Q6Aw=HWeW^gX6=GeuEv6=iB)suy_Rii)2RG9OPz1=I7yi^M9hD'
    'XI-!QI4s6$YENOyUBu7Piam>DC3L4Qcj1kKcaS;AoCm+N-|)p6)|$P=@WsnGH;Ecx93c>LbsfN>ZiVPP*A&5ZfG)|p+t(UXK0<@*j4AKP-0J{kic7f%eMQOp'
    'b3r)_&pO6}aumv)F=dg)Y`FX%Hl~~*tqzmPr~@pZ%%L@juTgZgqQ~#~4RfGb+>$4D1}viMJyfcDraCH1scqI;@?U*PY*x;t>BZl9nm79`pj;HIqRtN}au=(6'
    '%&@__kG3CLYxsh*-G^mHQrvp*I$Xz3oBuMgNs;B;GCgYHd>4xIIV|Pz`oWi7l9pZcrG0}koig5HOc~Y86nj5(@pK))qHZzBO^A&w+D+D$d(bz_tndd&TOGq0'
    'hDyShTj2v`iiPBL8blaIe4vc-TW~>n5IPU~M33-DAGim71)6YqXUhDV_y!8fqv#Dp`M4OZ>q&J(i;hE!3h$D_<px%Mr3I9ibjRi$^tsI*S4$qkJ6pUY3*n0-'
    'FwRz@w=}G*(X0`;fQZmk*rvKepSP)%mN38kLGRiM%FEd5R#5ojSkp^d8f0V7uF<Ehf+`*N#p*`7$A_IkRG1tJ<?XmU`>iQ8d<rhYS#u{;%)UXHF!B};`Ys9;'
    'Dzo!;*{ACO7I*6yJGvW2tcBeEXMs%PKF+K-Z#Swn<3D-7WP?_eGjSy#`=S7!l{^DB=N)@mKgmyKu{jIMw60Be)Fjc;Yelel&eD$nyjs-dRZknT(0m5$245ro'
    'F*-o#SD>Tl@q}WYg7OUKQGAVzzy2r>EPn1EaW6AP-DpZ)Ng8UODC=f1#CSUb)rU33qV{l^4OSgxtnhmemt>k)XB|};nV%IRJb%`na}Ra?(jf=m_$aiU^a&{U'
    'F&t}viNQYZ(5EeJ4!aVso5G?$10{%}h2F#icueuCXR|Lv_Kn1Tvo8{)vQ2+3#oj4&eSc7rb6KnF09MZF|LjM}ic3x2HgBmj#`{1{iM!y>lJnA`tT?--#9>b~'
    '3F#7Pd_!y5<|jkYG%hG>UYwT_XX}=vDC=ai3OK=1GQ{m^L(U5rlx><<nnpP;|7CfcV(SXZ0V#3JsQ9zo*oB<6>4I*y+@wG6t<QSJc^hs<PeFq#8*={51n)jU'
    '1JfN@%0(}av<;LwIYTFh#Quw#e9>~0h+RoHOPj`*78p!j+U46JNe9z&M3#ML7UW)2;?|7j#qB*MF72v1rn>Rzx|4-=R%Ezk_k#Tk&Qq2X2+C8Q*7vUcX=|Rc'
    '^^z#N_-s&~a(GEHa&^OaUPT~*jv;K$1!cr<f1dKd53SQknW{hHX-TYmeu#Dzc~aA7yd&TT(DEj2a$?FRET-r($xV~y^;kqf*~?SDvkX5?xLL__{?ucyUIk@J'
    'VXj%h)RI0&+4rz!u9<Y5`ZFs;jI4Z+O??nLe&iGSG{6%xPC$0^h(xD(Pv6hmume^4w7$;2XZi@dY<#)e!BlluUe%vQOPzYb>^o06L38_-@|1_FF3&xl_r%=E'
    'qC+>h+Wj{*-F_HyaP0MeJaXvN9ydRoHHA+kGi|Ao;ZyA@51oA5K7P}1vg>a>eD&I2!ML2e-}ZW)xQk}Yh7wDBvcoM!0@@3AkyKcwh4>e;m+bfrk}K`~2qCcX'
    'SCap)KOQ;k;~lcU3-QDpzzUsAnxE(L+ka+$QOk(^Ip&CSYZc6hyEH0!em`S99c!dauk?zzyVjNHJQBI7(l;;Go2>`>CI83eP`#(YUU6f+QpUITSJ7#71yA1p'
    'Gw%Jn@(Vo`_KNs?AGgGO;uo*?{VQjCD(sbB>6KpTm0szUUg?!y>6KpTm7lBfKhi-}R{')
_glyphs = {}


def _glyph(c):
    if not _glyphs:
        raw = np.frombuffer(zlib.decompress(base64.b85decode(_CELLS)), np.uint8)
        a = np.stack([raw >> 4, raw & 15], 1).ravel()[:32 * sum(_WIDTH)].reshape(32, -1) / 15.0
        x = 0
        for ch, w in zip(_CHARS, _WIDTH):
            _glyphs[ch] = a[:, x:x + w]
            x += w
    if c not in _glyphs:
        c = unicodedata.normalize('NFD', c)[0]
    return _glyphs.get(c)


def _blur(a, r):
    k = np.exp(-np.arange(-3 * r, 3 * r + 1) ** 2 / (2.0 * r * r))
    k /= k.sum()
    a = np.apply_along_axis(np.convolve, 0, a, k, 'same')
    return np.apply_along_axis(np.convolve, 1, a, k, 'same')


def name_image(name):
    """(light, alpha), both 32 x 393, 0 - 1: white capitals with a soft shadow, as the game's own names"""
    ink = np.zeros((NAME_H, 2400))
    x = 4
    for c in ' '.join(name.split()).upper():
        g = _glyph(c) if c != ' ' else None
        if c == ' ':
            x += 8
        elif g is not None and x + g.shape[1] < 2390:
            ink[:, x:x + g.shape[1]] = np.maximum(ink[:, x:x + g.shape[1]], g)
            x += g.shape[1] - 2
    ink = ink[:, :x + 4]
    if ink.shape[1] > NAME_W - 4:           # a long name is squeezed to fit
        w = NAME_W - 4
        at = np.linspace(0, ink.shape[1], w + 1)
        total = np.concatenate([np.zeros((NAME_H, 1)), np.cumsum(ink, 1)], 1)
        edge = np.stack([np.interp(at, np.arange(total.shape[1]), row) for row in total])
        ink = np.diff(edge, axis=1) / (at[1] - at[0])
    full = np.zeros((NAME_H, NAME_W))
    left = (NAME_W - ink.shape[1]) // 2
    full[:, left:left + ink.shape[1]] = ink
    low = np.zeros_like(full)
    low[3:, 1:] = full[:-3, :-1]
    shade = np.clip(_blur(np.maximum(low, full), 1) * 1.3, 0, 1) * 0.9
    alpha = full + shade * (1 - full)
    return np.divide(full, alpha, out=np.zeros_like(full), where=alpha > 0), alpha


def _colours(px, n):
    """n colours that show the pixels best: boxes split in the middle, then a few rounds of averaging"""
    px = px.astype(np.float32)
    boxes = [np.arange(len(px))]
    while len(boxes) < n:
        spread = [(np.ptp(px[b], 0).max() * len(b) ** 0.5 if len(b) > 1 else 0) for b in boxes]
        k = int(np.argmax(spread))
        if spread[k] == 0:
            break
        b = boxes.pop(k)
        axis = int(np.argmax(np.ptp(px[b], 0)))
        b = b[np.argsort(px[b, axis], kind='stable')]
        boxes += [b[:len(b) // 2], b[len(b) // 2:]]
    pal = np.array([px[b].mean(0) for b in boxes])
    for _ in range(4):
        near = _nearest(px, pal)
        for ch in range(3):
            pal[:, ch] = np.bincount(near, px[:, ch], len(pal)) / np.maximum(np.bincount(near, minlength=len(pal)), 1)
    return pal, _nearest(px, pal)


def _nearest(px, pal):
    d = (px ** 2).sum(1)[:, None] - 2 * px @ pal.T + (pal ** 2).sum(1)[None]
    return d.argmin(1)


def fit(rgb):
    """any picture (height x width x 3) as 96 x 160: the middle of it, averaged, nothing is stretched"""
    a = np.asarray(rgb, np.float64)[..., :3]
    h, w = a.shape[:2]
    if w * PIC_H > h * PIC_W:
        n = max(1, round(h * PIC_W / PIC_H))
        a = a[:, (w - n) // 2:(w - n) // 2 + n]
    else:
        n = max(1, round(w * PIC_H / PIC_W))
        a = a[(h - n) // 2:(h - n) // 2 + n]
    for axis, size in ((0, PIC_H), (1, PIC_W)):
        a = np.moveaxis(a, axis, 0)
        total = np.concatenate([np.zeros((1,) + a.shape[1:]), np.cumsum(a, 0)])
        at = np.linspace(0, len(a), size + 1)
        low = np.minimum(at.astype(int), len(a) - 1)
        part = (at - low)[(...,) + (None,) * (a.ndim - 1)]
        edge = total[low] * (1 - part) + total[low + 1] * part
        a = np.moveaxis(np.diff(edge, axis=0) * size / len(a), 0, axis)
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def make(rgb, name):
    """the card's bytes. rgb: 96 x 160 x 3, 0 - 255 (None: black)"""
    rgb = np.zeros((PIC_H, PIC_W, 3)) if rgb is None else np.asarray(rgb)[..., :3]
    if rgb.shape != (PIC_H, PIC_W, 3):
        raise ValueError('the picture must be 160 x 96')
    image, pals = np.zeros((128, 512), np.uint8), np.zeros((2, 256, 4), np.uint8)   # alpha, red, green, blue
    pal, idx = _colours(rgb.reshape(-1, 3), 255)
    idx = idx.reshape(PIC_H, PIC_W) + 1
    y, x = np.mgrid[0:PIC_H, 0:PIC_W]               # round corners, as the game's pictures have
    dx, dy = np.maximum(5.5 - np.minimum(x, PIC_W - 1 - x), 0), np.maximum(5.5 - np.minimum(y, PIC_H - 1 - y), 0)
    idx[dx * dx + dy * dy > 33] = 0
    image[:PIC_H, :PIC_W] = idx
    pals[0, 1:len(pal) + 1, 1:] = np.clip(np.round(pal), 0, 255)
    pals[0, 1:, 0] = 255
    light, alpha = name_image(name)
    image[PIC_H:PIC_H + NAME_H, :NAME_W] = np.round(alpha * 15).astype(np.uint8) << 4 | np.round(light * 15).astype(np.uint8)
    n = np.arange(256)
    pals[1, :, 0] = (n >> 4) * 17
    pals[1, :, 1:] = ((n & 15) * 17)[:, None]
    return b'DSC1' + image.tobytes() + pals.tobytes()


def show(card):
    """(picture, name) of a card as height x width x 4 arrays, red green blue alpha"""
    if len(card) != SIZE or card[:4] != b'DSC1':
        raise ValueError('not a stage card')
    image = np.frombuffer(card, np.uint8, 512 * 128, 4).reshape(128, 512)
    pals = np.frombuffer(card, np.uint8, 2048, 4 + 512 * 128).reshape(2, 256, 4)[..., [1, 2, 3, 0]]
    return pals[0][image[:PIC_H, :PIC_W]], pals[1][image[PIC_H:PIC_H + NAME_H, :NAME_W]]
