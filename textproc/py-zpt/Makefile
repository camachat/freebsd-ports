PORTNAME=	zpt
PORTVERSION=	2.5
PORTREVISION=	2
CATEGORIES=	textproc python
MASTER_SITES=	SF
PKGNAMEPREFIX=	${PYTHON_PKGNAMEPREFIX}
DISTNAME=	ZopePageTemplates-${PORTVERSION}

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Zope-less version of Zope Page Templates
WWW=		https://zpt.sourceforge.net/

DEPRECATED=	Python 2 code, fails to import on Python 3, use textproc/py-chameleon instead
EXPIRATION_DATE=2027-02-28

USES=		python tar:tgz
USE_PYTHON=	distutils autoplist
WRKSRC=		${WRKDIR}/ZopePageTemplates
NO_ARCH=	yes

.include <bsd.port.mk>
