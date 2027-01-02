PORTNAME=	Net-SSLeay
PORTVERSION=	2.00
CATEGORIES=	security perl5
MASTER_SITES=	CPAN
MASTER_SITE_SUBDIR=	CPAN:CHRISN
PKGNAMEPREFIX=	p5-

MAINTAINER=	perl@FreeBSD.org
COMMENT=	Perl5 interface to SSL
WWW=		https://metacpan.org/release/Net-SSLeay

LICENSE=	OpenSSL

TEST_DEPENDS=	p5-Test-Pod>=1.41:devel/p5-Test-Pod

USES=		perl5 shebangfix ssl
USE_PERL5=	configure
SHEBANG_FILES=	examples/*.pl

CONFIGURE_ENV=	OPENSSL_PREFIX=${OPENSSLBASE}

PORTEXAMPLES=	*

OPTIONS_DEFINE=	EXAMPLES

post-install:
	${STRIP_CMD} ${STAGEDIR}${PREFIX}/${SITE_ARCH_REL}/auto/Net/SSLeay/SSLeay.so

post-install-EXAMPLES-on:
	@${MKDIR} ${STAGEDIR}${EXAMPLESDIR}
	${INSTALL_SCRIPT} ${WRKSRC}/examples/*.pl ${STAGEDIR}${EXAMPLESDIR}
	${INSTALL_DATA} ${WRKSRC}/examples/req.conf ${STAGEDIR}${EXAMPLESDIR}

.include <bsd.port.mk>
