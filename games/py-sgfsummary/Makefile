PORTNAME=	sgfsummary
PORTVERSION=	1.0
PORTREVISION=	2
CATEGORIES=	games python
MASTER_SITES=	http://gotools.sourceforge.net/sgfsummary/
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}
DISTNAME=	${PORTNAME}

MAINTAINER=	ports@FreeBSD.org
COMMENT=	SGF Summarizer
WWW=		http://gotools.sourceforge.net/sgfsummary/

DEPRECATED=	Python 2 code, depends on games/py-sgflib
EXPIRATION_DATE=2027-02-28

RUN_DEPENDS=	${PYTHON_SITELIBDIR}/sgflib.py:games/py-sgflib@${PY_FLAVOR}

USES=		python shebangfix tar:tgz
USE_PYTHON=	flavors
SHEBANG_FILES=	sgfsummary.py
WRKSRC=		${WRKDIR}/${PORTNAME}${PORTVERSION}
NO_BUILD=	yes
NO_ARCH=	yes

PLIST_FILES=	bin/sgfsummary.py

do-install:
	${INSTALL_SCRIPT} ${WRKSRC}/sgfsummary.py ${STAGEDIR}${PREFIX}/bin

.include <bsd.port.mk>
