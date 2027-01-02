PORTNAME=	after_commit_queue
PORTVERSION=	1.3.0
PORTREVISION=	2
CATEGORIES=	databases rubygems
MASTER_SITES=	RG

MAINTAINER=	ports@FreeBSD.org
COMMENT=	Allows to run callbacks after transaction is committed
WWW=		https://github.com/shellycloud/after_commit_queue

LICENSE=	MIT
LICENSE_FILE=	${WRKSRC}/MIT-LICENSE

DEPRECATED=	Abandoned upstream, repository archived, depends on EOL Rails 4.2
EXPIRATION_DATE=2027-02-28

RUN_DEPENDS?=	rubygem-activerecord4>=3.0:databases/rubygem-activerecord4

NO_ARCH=	yes
USES=		gem

.include <bsd.port.mk>
