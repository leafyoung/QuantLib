/* -*- mode: c++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*- */

/*
 Copyright (C) 2022 Skandinaviska Enskilda Banken AB (publ)

 This file is part of QuantLib, a free-software/open-source library
 for financial quantitative analysts and developers - http://quantlib.org/

 QuantLib is free software: you can redistribute it and/or modify it
 under the terms of the QuantLib license.  You should have received a
 copy of the license along with this program; if not, please email
 <quantlib-dev@lists.sf.net>. The license is also available online at
 <https://www.quantlib.org/license.shtml>.

 This program is distributed in the hope that it will be useful, but WITHOUT
 ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 FOR A PARTICULAR PURPOSE.  See the license for more details.
*/

#include "toplevelfixture.hpp"
#include "utilities.hpp"
#include <ql/experimental/volatility/sviinterpolation.hpp>
#include <ql/experimental/volatility/svismilesection.hpp>
#include <ql/pricingengines/blackformula.hpp>

using namespace QuantLib;
using namespace boost::unit_test_framework;

BOOST_FIXTURE_TEST_SUITE(QuantLibTests, TopLevelFixture)

BOOST_AUTO_TEST_SUITE(SviVolatilityTests)

BOOST_AUTO_TEST_CASE(testSviSmileSection) {

    BOOST_TEST_MESSAGE("Testing SviSmileSection construction...");

    Date today = Settings::instance().evaluationDate();

    // Test time based constructor
    Time tte = 11.0 / 365;
    Real forward = 123.45;
    Real a = -0.0666;
    Real b = 0.229;
    Real sigma = 0.337;
    Real rho = 0.439;
    Real m = 0.193;
    std::vector<Real> sviParameters = {a, b, sigma, rho, m};
    // Compute the strike that yields x (log-moneyness) equal to m,
    // this simplifies the variance expression to a+b*sigma so we can test the correctness
    // against the input parameters
    Real strike = forward * std::exp(m);
    ext::shared_ptr<SviSmileSection> time_section;

    BOOST_CHECK_NO_THROW(time_section =
                             ext::make_shared<SviSmileSection>(tte, forward, sviParameters));
    BOOST_CHECK_EQUAL(time_section->atmLevel(), forward);
    QL_CHECK_CLOSE(time_section->variance(strike), a + b * sigma, 1E-10);

    // Test date based constructor
    Date date = today + Period(11, Days);
    ext::shared_ptr<SviSmileSection> date_section;

    BOOST_CHECK_NO_THROW(date_section =
                             ext::make_shared<SviSmileSection>(date, forward, sviParameters));

    BOOST_CHECK_EQUAL(date_section->atmLevel(), forward);
    QL_CHECK_CLOSE(date_section->variance(strike), a + b * sigma, 1E-10);
}

BOOST_AUTO_TEST_CASE(testSviRightWingSlope) {

    BOOST_TEST_MESSAGE("Testing SviSmileSection right wing slope bound...");

    // The right wing of the total variance has slope b(1+rho); the call price
    // vanishes at large strikes only if that slope is below 2.
    const Time tte = 1.0;
    const Real forward = 1.0;
    const Real a = 0.01, sigma = 0.1, m = 0.0;

    struct Case { Real b, rho; bool accepted; };
    const std::vector<Case> cases = {
        {1.0, 0.0, true},   // slope 1
        {1.5, 0.0, true},   // slope 1.5
        {1.0, 0.5, true},   // slope 1.5
        {1.0, 0.99, true},  // slope 1.99, left slope 0.01
        {1.25, 0.6, false}, // slope exactly 2, left slope 0.5
        {1.2, 0.8, false},  // slope 2.16, left slope 0.24
        {1.0, -0.7, true},  // right slope 0.3, left slope 1.7
        {2.5, -0.7, false}, // right slope 0.75, left slope 4.25
        {2.0, 0.0, false},  // slope 2: the call price does not vanish
        {2.6, -0.2, false}, // slope 2.08
        {3.0, 0.0, false},  // slope 3
        {2.0, 0.5, false},  // slope 3
        {4.0, 0.0, false},  // slope 4
        {4.1, 0.0, false}   // slope 4.1
    };

    for (const auto& c : cases) {
        const std::vector<Real> params = {a, c.b, sigma, c.rho, m};
        if (c.accepted) {
            BOOST_CHECK_NO_THROW(SviSmileSection(tte, forward, params));
        } else {
            BOOST_CHECK_THROW(SviSmileSection(tte, forward, params), Error);
        }
    }
}

BOOST_AUTO_TEST_CASE(testSviCallPriceTail) {

    BOOST_TEST_MESSAGE("Testing SviSmileSection call price at large strikes...");

    // Reference call prices (discount 1) from an independent evaluation of
    // C = N(d1) - K N(d2) with the SVI total variance at k = log(K/F).
    const Time tte = 1.0;
    const Real forward = 1.0;
    const Real a = 0.01, sigma = 0.1, m = 0.0;

    struct Case { Real b, rho, call8, call12; };
    const std::vector<Case> cases = {
        {1.0, 0.0, 0.0460002960118183, 0.0252096521658758},
        {1.5, 0.0, 0.203208556515268, 0.179667838163160},
        {1.0, 0.5, 0.203193316009886, 0.179660204409079},
        {1.0, -0.5, 0.000507283716789485, 0.0000458947549149203}
    };

    for (const auto& c : cases) {
        SviSmileSection section(tte, forward, {a, c.b, sigma, c.rho, m});
        const Real low = section.optionPrice(forward * std::exp(8.0), Option::Call);
        const Real high = section.optionPrice(forward * std::exp(12.0), Option::Call);
        QL_CHECK_CLOSE(low, c.call8, 1.0e-4);
        QL_CHECK_CLOSE(high, c.call12, 1.0e-4);
        // an arbitrage-free call price decreases in the strike
        if (!(high < low))
            BOOST_ERROR("call price does not decrease at large strikes (b=" << c.b
                        << ", rho=" << c.rho << "): " << low << " -> " << high);
    }

    // The wing slope b(1+rho) = 3 makes the call price rise towards the forward;
    // such a smile is rejected at construction.
    BOOST_CHECK_THROW(SviSmileSection(tte, forward, {a, 3.0, sigma, 0.0, m}), Error);
}

BOOST_AUTO_TEST_CASE(testSviInterpolationWingSlope) {

    BOOST_TEST_MESSAGE("Testing SviInterpolation calibration under the wing slope bound...");

    const Time tte = 1.0;
    const Real forward = 1.0;
    const std::vector<Real> source = {0.01, 1.0, 0.1, 0.5, 0.0}; // slope 1.5
    SviSmileSection reference(tte, forward, source);

    std::vector<Real> strikes, vols;
    for (Real k = -1.5; k <= 1.5001; k += 0.25) {
        strikes.push_back(forward * std::exp(k));
        vols.push_back(reference.volatility(strikes.back()));
    }

    SviInterpolation fit(strikes.begin(), strikes.end(), vols.begin(), tte, forward,
                         Null<Real>(), Null<Real>(), Null<Real>(), Null<Real>(),
                         Null<Real>(), false, false, false, false, false, true);
    fit.update();
    QL_CHECK_SMALL(fit.rmsError(), 1.0e-4);
    BOOST_CHECK_MESSAGE(fit.b() * (1.0 + fit.rho()) < 2.0,
                        "calibrated right wing slope " << fit.b() * (1.0 + fit.rho())
                        << " is not below 2");

    // With rho fixed at a positive value the default seed for b must also satisfy the bound.
    SviInterpolation fixedRho(strikes.begin(), strikes.end(), vols.begin(), tte, forward,
                              Null<Real>(), Null<Real>(), Null<Real>(), 0.5, Null<Real>(),
                              false, false, false, true, false, true);
    fixedRho.update();
    QL_CHECK_SMALL(fixedRho.rmsError(), 1.0e-4);
    BOOST_CHECK_MESSAGE(fixedRho.b() * (1.0 + fixedRho.rho()) < 2.0,
                        "calibrated right wing slope with fixed rho is not below 2");

    // With b fixed and rho free, the admissible rho depends on b.
    std::vector<Real> fixedBSource = {0.01, 0.9, 0.1, 0.95, 0.2};
    SviSmileSection steep(tte, forward, fixedBSource);
    std::vector<Real> steepVols;
    for (Real strike : strikes)
        steepVols.push_back(steep.volatility(strike));
    SviInterpolation fixedB(strikes.begin(), strikes.end(), steepVols.begin(), tte, forward,
                            Null<Real>(), 1.5, Null<Real>(), Null<Real>(), Null<Real>(),
                            false, true, false, false, false, true);
    BOOST_CHECK_NO_THROW(fixedB.update());
    QL_CHECK_CLOSE(fixedB.b(), 1.5, 1.0e-12);
    BOOST_CHECK_MESSAGE(fixedB.b() * (1.0 + fixedB.rho()) < 2.0,
                        "calibrated right wing slope with fixed b is not below 2");
    BOOST_CHECK_MESSAGE(fixedB.rho() > 0.25,
                        "calibrated rho " << fixedB.rho() << " should lie near its upper bound");

    // With b and rho both fixed, rho is kept as given, also close to the admissible edge.
    SviInterpolation bothFixed(strikes.begin(), strikes.end(), vols.begin(), tte, forward,
                               Null<Real>(), 1.5, Null<Real>(), 0.3333333, Null<Real>(),
                               false, true, false, true, false, true);
    BOOST_CHECK_NO_THROW(bothFixed.update());
    QL_CHECK_CLOSE(bothFixed.rho(), 0.3333333, 1.0e-10);
    QL_CHECK_CLOSE(bothFixed.b(), 1.5, 1.0e-12);

    // A fixed rho beyond the range of the transformation is not replaced by another value.
    SviInterpolation edgeRho(strikes.begin(), strikes.end(), vols.begin(), tte, forward,
                             Null<Real>(), Null<Real>(), Null<Real>(), 0.9999995, Null<Real>(),
                             false, false, false, true, false, true);
    BOOST_CHECK_THROW(edgeRho.update(), Error);

    // A fixed pair with right wing slope above 2 is rejected.
    BOOST_CHECK_THROW(SviInterpolation(strikes.begin(), strikes.end(), vols.begin(), tte,
                                       forward, Null<Real>(), 1.5, Null<Real>(), 0.5,
                                       Null<Real>(), false, true, false, true, false, true),
                      Error);
}

BOOST_AUTO_TEST_CASE(testSviLeftWingSlope) {

    BOOST_TEST_MESSAGE("Testing SviSmileSection left wing slope bound...");

    // The left wing of the total variance has slope b(1-rho); it is below 2.
    const Time tte = 1.0;
    const Real forward = 1.0;
    const Real a = 0.01, sigma = 0.1, m = 0.0;

    struct Case { Real b, rho; bool accepted; };
    const std::vector<Case> cases = {
        {1.0, -0.5, true},      // left slope 1.5
        {1.17, -0.7, true},     // left slope 1.989
        {1.25, -0.6, false},    // left slope exactly 2
        {1.2, -0.7, false},     // left slope 2.04
        {1.25, -0.6000001, false},  // left slope just above 2
        {2.0, -0.2, false},     // left slope 2.4
        {2.35, -0.7, false},    // left slope 3.995
        {1.0, -0.9, true},      // left slope 1.9
        {1.1, -0.9, false},     // left slope 2.09
        {0.5, 0.9, true},       // right slope 0.95, left slope 0.05
        {1.0, 0.0, true},       // both slopes 1
        {0.0, -0.5, true}       // flat wings
    };

    for (const auto& c : cases) {
        const std::vector<Real> params = {a, c.b, sigma, c.rho, m};
        if (c.accepted) {
            BOOST_CHECK_NO_THROW(SviSmileSection(tte, forward, params));
        } else {
            BOOST_CHECK_THROW(SviSmileSection(tte, forward, params), Error);
        }
    }
}

BOOST_AUTO_TEST_CASE(testSviPutPriceTail) {

    BOOST_TEST_MESSAGE("Testing SVI put price convexity at small strikes...");

    // Reference put prices (discount 1) from an independent evaluation of
    // P = K N(-d2) - N(-d1) with the SVI total variance at k = log(K/F), at the
    // strikes K - d, K, K + d with d = K/10 for K = exp(-8) and K = exp(-10).
    // A left slope above 2, or exactly 2 with a + 2m < 2, makes the second difference in the
    // strike negative at small enough strikes; a slope below 2 is necessary, not sufficient,
    // for convexity.
    const Real a = 0.01, sigma = 0.1, m = 0.0;

    struct Case {
        Real b, rho;
        Real exponent;
        Real put[3];
        Real butterfly;
    };
    const std::vector<Case> cases = {
        {1.0, -0.5, 8.0,
         {6.11531152736323e-5, 6.81637637609019e-5, 7.51950743644259e-5}, 2.0662116e-8},
        {1.0, -0.5, 10.0,
         {7.78482698760264e-6, 8.67800722539905e-6, 9.57393839848937e-6}, 2.7509353e-9},
        {1.25, -0.6, 8.0,
         {0.000122783027718293, 0.000136240398321269, 0.000149676988200259}, -2.0780724e-8},
        {2.35, -0.7, 8.0,
         {0.000268715208215838, 0.000297909024330699, 0.000327026621164151}, -7.6219281e-8},
        {2.35, -0.7, 10.0,
         {3.76295535596195e-5, 4.17489443769696e-5, 4.58613473944644e-5}, -6.9877999e-9}
    };

    for (const auto& c : cases) {
        const Real strike = std::exp(-c.exponent);
        const Real step = strike / 10.0;
        Real put[3];
        for (Size j = 0; j < 3; ++j) {
            const Real k = std::log(strike + (Real(j) - 1.0) * step);
            const Real variance = detail::sviTotalVariance(a, c.b, sigma, c.rho, m, k);
            put[j] = blackFormula(Option::Put, strike + (Real(j) - 1.0) * step, 1.0,
                                  std::sqrt(variance));
            QL_CHECK_CLOSE(put[j], c.put[j], 1.0e-6);
        }
        const Real butterfly = put[0] - 2.0 * put[1] + put[2];
        QL_CHECK_CLOSE(butterfly, c.butterfly, 1.0e-3);
        if (c.b * (1.0 - c.rho) >= 2.0)
            BOOST_CHECK_MESSAGE(butterfly < 0.0,
                                "put butterfly " << butterfly << " is not negative (b=" << c.b
                                << ", rho=" << c.rho << ", K=exp(-" << c.exponent << "))");
    }

    // The parameters with left slope 3.995 are rejected at construction.
    BOOST_CHECK_THROW(SviSmileSection(1.0, 1.0, {a, 2.35, sigma, -0.7, m}), Error);
}

BOOST_AUTO_TEST_CASE(testSviInterpolationLeftWingSlope) {

    BOOST_TEST_MESSAGE("Testing SviInterpolation calibration under the left wing slope bound...");

    const Time tte = 1.0;
    const Real forward = 1.0;
    const std::vector<Real> source = {0.01, 1.0, 0.1, -0.6, 0.0}; // left slope 1.6
    SviSmileSection reference(tte, forward, source);

    std::vector<Real> strikes, vols;
    for (Real k = -1.5; k <= 1.5001; k += 0.25) {
        strikes.push_back(forward * std::exp(k));
        vols.push_back(reference.volatility(strikes.back()));
    }

    auto checkSlopes = [](const SviInterpolation& fit, const char* label) {
        BOOST_CHECK_MESSAGE(fit.b() * (1.0 - fit.rho()) < 2.0,
                            label << ": calibrated left wing slope "
                                  << fit.b() * (1.0 - fit.rho()) << " is not below 2");
        BOOST_CHECK_MESSAGE(fit.b() * (1.0 + fit.rho()) < 2.0,
                            label << ": calibrated right wing slope "
                                  << fit.b() * (1.0 + fit.rho()) << " is not below 2");
    };

    SviInterpolation freeFit(strikes.begin(), strikes.end(), vols.begin(), tte, forward,
                          Null<Real>(), Null<Real>(), Null<Real>(), Null<Real>(),
                          Null<Real>(), false, false, false, false, false, true);
    freeFit.update();
    QL_CHECK_SMALL(freeFit.rmsError(), 1.0e-4);
    checkSlopes(freeFit, "free");

    SviInterpolation fixedRho(strikes.begin(), strikes.end(), vols.begin(), tte, forward,
                              Null<Real>(), Null<Real>(), Null<Real>(), -0.6, Null<Real>(),
                              false, false, false, true, false, true);
    fixedRho.update();
    QL_CHECK_SMALL(fixedRho.rmsError(), 1.0e-4);
    QL_CHECK_CLOSE(fixedRho.rho(), -0.6, 1.0e-12);
    checkSlopes(fixedRho, "fixed rho");

    // A fixed b of 1.5 with free rho: the admissible rho is (-1/3, 1/3), so the fit is
    // pushed to the lower end by the left-skewed data.
    SviInterpolation fixedB(strikes.begin(), strikes.end(), vols.begin(), tte, forward,
                            Null<Real>(), 1.5, Null<Real>(), Null<Real>(), Null<Real>(),
                            false, true, false, false, false, true);
    BOOST_CHECK_NO_THROW(fixedB.update());
    QL_CHECK_CLOSE(fixedB.b(), 1.5, 1.0e-12);
    checkSlopes(fixedB, "fixed b");
    BOOST_CHECK_MESSAGE(fixedB.rho() < -0.25,
                        "calibrated rho " << fixedB.rho() << " should lie near its lower bound");

    // A fixed pair with left wing slope above 2 is rejected.
    BOOST_CHECK_THROW(SviInterpolation(strikes.begin(), strikes.end(), vols.begin(), tte,
                                       forward, Null<Real>(), 1.5, Null<Real>(), -0.5,
                                       Null<Real>(), false, true, false, true, false, true),
                      Error);

    // The transformation never leaves the admissible set on the left either.
    detail::SviSpecs specs;
    const std::vector<bool> isFixed(5, false);
    const std::vector<Real> params(5, Null<Real>());
    for (Real x3 = -1.5707963; x3 <= 1.5708; x3 += 0.1) {
        for (Real x1 : std::vector<Real>{-1.0e6, 0.0, 1.0e6}) {
            const Array x = {0.3, x1, 0.2, x3, 0.0};
            const Array y = specs.direct(x, isFixed, params, forward);
            BOOST_CHECK_MESSAGE(y[1] * (1.0 - y[3]) < 2.0,
                                "left wing slope " << y[1] * (1.0 - y[3]) << " not below 2");
        }
    }
    // The draws for rho and b run over the whole unit interval, including both ends, where
    // the factor eps2 keeps the guess strictly inside the admissible set.
    for (Real rhoDraw = 0.0; rhoDraw <= 1.0001; rhoDraw += 0.1) {
        for (Real bDraw : std::vector<Real>{0.0, 0.5, 1.0}) {
            Array values(5);
            const std::vector<Real> seq = {0.5, std::min<Real>(rhoDraw, 1.0), 0.5, bDraw, 0.5};
            specs.guess(values, isFixed, forward, tte, seq, std::vector<Real>());
            BOOST_CHECK_NO_THROW(detail::checkSviParameters(values[0], values[1], values[2],
                                                            values[3], values[4], tte));
            BOOST_CHECK_MESSAGE(values[1] * (1.0 - values[3]) < 2.0,
                                "guess left wing slope not below 2");
        }
    }
    // The same with b fixed: rho is drawn over the interval admitted for that b.
    for (Real bFix : std::vector<Real>{0.5, 1.5, 1.9}) {
        const std::vector<bool> bFixed = {false, true, false, false, false};
        for (Real rhoDraw : std::vector<Real>{0.0, 0.3, 0.5, 0.7, 1.0}) {
            Array values = {0.0, bFix, 0.0, 0.0, 0.0};
            const std::vector<Real> seq = {0.5, rhoDraw, 0.5, 0.5};
            specs.guess(values, bFixed, forward, tte, seq, std::vector<Real>());
            BOOST_CHECK_NO_THROW(detail::checkSviParameters(values[0], values[1], values[2],
                                                            values[3], values[4], tte));
            BOOST_CHECK_MESSAGE(values[1] * (1.0 - values[3]) < 2.0,
                                "guess left wing slope above 2 with fixed b");
        }
    }
}

BOOST_AUTO_TEST_CASE(testSviTransformationRange) {

    BOOST_TEST_MESSAGE("Testing SviSpecs parameter transformation range...");

    detail::SviSpecs specs;
    const std::vector<bool> isFixed(5, false);
    const std::vector<Real> params(5, Null<Real>());
    const Real forward = 1.0;
    const Time tte = 1.0;

    std::vector<Real> angles = {-M_PI / 2, M_PI / 2};
    for (Real x3 = -1.5; x3 <= 1.5; x3 += 0.1)
        angles.push_back(x3);

    // Every parameter set the transformation can produce is admissible.
    for (Real x3 : angles) {
        for (Real x1 : std::vector<Real>{-1.0e6, -10.0, 0.0, 10.0, 1.0e6}) {
            const Array x = {0.3, x1, 0.2, x3, 0.0};
            const Array y = specs.direct(x, isFixed, params, forward);
            BOOST_CHECK_NO_THROW(detail::checkSviParameters(y[0], y[1], y[2], y[3], y[4], tte));
        }
    }

    // The random guesses used for restarts are admissible as well.
    for (Real r = 0.05; r < 1.0; r += 0.1) {
        for (Real r3 = 0.0; r3 <= 1.0; r3 += 0.1) {
            Array values(5);
            const std::vector<Real> seq = {r, r3, r, r, r};
            specs.guess(values, isFixed, forward, tte, seq, std::vector<Real>());
            BOOST_CHECK_NO_THROW(detail::checkSviParameters(values[0], values[1], values[2],
                                                            values[3], values[4], tte));
        }
    }

    // The same holds with b fixed and rho free.
    for (Real fixedB : std::vector<Real>{0.0, 0.5, 1.0, 1.5, 1.9}) {
        const std::vector<bool> bFixed = {false, true, false, false, false};
        const std::vector<Real> bParams = {Null<Real>(), fixedB, Null<Real>(), Null<Real>(),
                                           Null<Real>()};
        for (Real x3 : angles) {
            const Array x = {0.3, 0.0, 0.2, x3, 0.0};
            const Array y = specs.direct(x, bFixed, bParams, forward);
            BOOST_CHECK_NO_THROW(detail::checkSviParameters(y[0], y[1], y[2], y[3], y[4], tte));
        }
        for (Real r3 = 0.0; r3 <= 1.0; r3 += 0.1) {
            Array values = {0.0, fixedB, 0.0, 0.0, 0.0};
            const std::vector<Real> seq = {0.5, r3, 0.5, 0.5};
            specs.guess(values, bFixed, forward, tte, seq, std::vector<Real>());
            BOOST_CHECK_NO_THROW(detail::checkSviParameters(values[0], values[1], values[2],
                                                            values[3], values[4], tte));
        }
    }

    // The default rho lies inside the interval admitted for a fixed b, and equals -0.4 when
    // that is well inside it.
    struct SeedCase { Real fixedB, rho; };
    // The default is -0.4 unless the interval for b, (-h, h) with h = 2/b - 1, only reaches
    // half way to it: -h/2 = -1/6 for b = 1.5 and -1/38 for b = 1.9.
    const std::vector<SeedCase> seedCases = {
        {0.0, -0.4}, {0.9, -0.4}, {1.5, -1.0 / 6.0}, {1.9, -1.0 / 38.0}};
    for (const auto& sc : seedCases) {
        const Real fixedB = sc.fixedB;
        std::vector<Real> seedParams = {Null<Real>(), fixedB, Null<Real>(), Null<Real>(),
                                        Null<Real>()};
        std::vector<bool> seedFixed = {false, true, false, false, false};
        specs.defaultValues(seedParams, seedFixed, forward, tte, std::vector<Real>());
        BOOST_CHECK_NO_THROW(detail::checkSviParameters(seedParams[0], seedParams[1],
                                                        seedParams[2], seedParams[3],
                                                        seedParams[4], tte));
        QL_CHECK_CLOSE(seedParams[3], sc.rho, 1.0e-12);
    }

    // With b free the default rho is -0.4.
    {
        std::vector<Real> seedParams(5, Null<Real>());
        std::vector<bool> noneFixed(5, false);
        specs.defaultValues(seedParams, noneFixed, forward, tte, std::vector<Real>());
        QL_CHECK_CLOSE(seedParams[3], -0.4, 1.0e-12);
    }

    // The default seed for b keeps both wing slopes at most 1.
    for (Real seedRho : std::vector<Real>{-0.9, -0.4, 0.0, 0.4, 0.9}) {
        std::vector<Real> seedParams = {Null<Real>(), Null<Real>(), Null<Real>(), seedRho,
                                        Null<Real>()};
        std::vector<bool> rhoFixed = {false, false, false, true, false};
        specs.defaultValues(seedParams, rhoFixed, forward, tte, std::vector<Real>());
        QL_CHECK_CLOSE(seedParams[1] * (1.0 + std::fabs(seedRho)), 1.0, 1.0e-12);
        BOOST_CHECK_NO_THROW(detail::checkSviParameters(seedParams[0], seedParams[1],
                                                        seedParams[2], seedParams[3],
                                                        seedParams[4], tte));
    }

    // The supremum of b is set by the steeper wing.
    for (Real r : std::vector<Real>{-0.9, -0.5, 0.0, 0.5, 0.9})
        QL_CHECK_CLOSE(detail::sviMaxB(r) * (1.0 + std::fabs(r)), 2.0, 1.0e-12);

    // inverse undoes direct for b.
    for (Real yRho : std::vector<Real>{-0.9, -0.4, 0.5}) {
        const Array y = {0.02, 0.8, 0.2, yRho, 0.1};
        const Array x = specs.inverse(y, isFixed, params, forward);
        const Array roundTrip = specs.direct(x, isFixed, params, forward);
        QL_CHECK_CLOSE(roundTrip[1], y[1], 1.0e-8);
    }

    // inverse undoes direct for rho when b is fixed.
    const std::vector<bool> bFixed = {false, true, false, false, false};
    const std::vector<Real> bParams = {Null<Real>(), 1.5, Null<Real>(), Null<Real>(), Null<Real>()};
    const Array yFixed = {0.02, 1.5, 0.2, 0.2, 0.1};
    const Array xFixed = specs.inverse(yFixed, bFixed, bParams, forward);
    const Array roundTripFixed = specs.direct(xFixed, bFixed, bParams, forward);
    QL_CHECK_CLOSE(roundTripFixed[3], yFixed[3], 1.0e-8);

    // A rho between the range of the transformation and the end of the admitted interval
    // is mapped to the end of the range.
    const Array yEdge = {0.02, 1.5, 0.2, 0.33333333, 0.1};
    const Array xEdge = specs.inverse(yEdge, bFixed, bParams, forward);
    const Array roundTripEdge = specs.direct(xEdge, bFixed, bParams, forward);
    QL_CHECK_CLOSE(roundTripEdge[3], yEdge[3], 1.0e-3);
}

BOOST_AUTO_TEST_SUITE_END()

BOOST_AUTO_TEST_SUITE_END()
