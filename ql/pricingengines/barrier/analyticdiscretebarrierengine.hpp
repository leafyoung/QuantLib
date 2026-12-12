/* -*- mode: c++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*- */

/*
 Copyright (C) 2026 Yang Ye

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

/*! \file analyticdiscretebarrierengine.hpp
    \brief Barrier option engine with discrete monitoring (continuity correction)
*/

#ifndef quantlib_analytic_discrete_barrier_engine_hpp
#define quantlib_analytic_discrete_barrier_engine_hpp

#include <ql/pricingengines/barrier/analyticbarrierengine.hpp>
#include <ql/time/period.hpp>

namespace QuantLib {

    //! Barrier option engine for discretely monitored barriers
    /*! Applies the continuity correction of Broadie, Glasserman and Kou,
        "A Continuity Correction for Discrete Barrier Options",
        Mathematical Finance 7(4), 1997, pp. 325-349: the price is that of
        the continuously monitored option (AnalyticBarrierEngine) with the
        barrier \f$ H \f$ moved away from the spot to
        \f$ H e^{\pm\beta\sigma\sqrt{\Delta t}} \f$ (up barriers +, down
        barriers -), where \f$ \beta = -\zeta(1/2)/\sqrt{2\pi} \approx 0.5826 \f$.

        The correction assumes \f$ N \f$ equally spaced monitoring dates, the
        last at maturity, and \f$ \Delta t = T/N \f$.  The grid is rebuilt from
        the reference date of the volatility term structure (the
        settlement-adjusted evaluation date for a floating one) at every
        calculation, so a seasoned option needs either the number \f$ N \f$
        of dates still to come, or the monitoring period.  With a period,
        \f$ N \f$ is the number of dates reference date plus \f$ k \f$
        periods, \f$ k \ge 1 \f$, that fall before maturity, plus maturity itself (calendar
        dates, no business-day adjustment); the correction uses their
        average spacing \f$ \Delta t = T/N \f$, so a last interval shorter
        than a period counts as one step.  A period longer than the life is a
        single date.  A stub before the first remaining date cannot be
        represented.  Only plain-vanilla European payoffs without rebate are
        supported.  \f$ \sigma \f$ is the Black volatility at the expiry and
        the strike and \f$ T \f$ the time to expiry on the clock of the
        volatility surface; the result is stated for a constant volatility.
        When the strike lies beyond the barrier (up call with
        \f$ K \ge H \f$, down put with \f$ K \le H \f$) the last monitoring
        date decides the payoff and the result is exact: zero for a
        knock-out, the vanilla price for a knock-in.

        \warning The correction is asymptotic: regular barriers are also
                 approximate at one or two monitoring dates.  With a
                 single date every payoff is decided at maturity, but only
                 the shapes beyond the barrier are priced exactly; the
                 others are off by several percent for regular barriers
                 and by far more for reverse ones, and a knock-in that
                 cannot be triggered still gets a positive price.  Reverse
                 barriers (up calls, down puts) are much less accurate at
                 coarse monitoring; a knock-in carries the opposite-signed
                 error of the matching knock-out.  The price is
                 discontinuous in the strike at \f$ K = H \f$.  With zero
                 volatility and the spot on the barrier, the value follows
                 the convention of AnalyticBarrierEngine (the barrier is
                 hit at the valuation date), which differs from the price
                 for any positive volatility.

        \ingroup barrierengines

        \test the correctness of the returned value is tested in
              DiscreteBarrierOptionTests
    */
    class AnalyticDiscreteBarrierEngine : public BarrierOption::engine {
      public:
        AnalyticDiscreteBarrierEngine(ext::shared_ptr<GeneralizedBlackScholesProcess> process,
                                      Size monitoringSteps);
        //! monitoring every \p monitoringPeriod, counted from the volatility reference date
        AnalyticDiscreteBarrierEngine(ext::shared_ptr<GeneralizedBlackScholesProcess> process,
                                      const Period& monitoringPeriod);
        void calculate() const override;

      private:
        Size monitoringDates(const Date& expiry) const;
        ext::shared_ptr<GeneralizedBlackScholesProcess> process_;
        Size monitoringSteps_ = 0; // zero when the period is used
        Period monitoringPeriod_;
        ext::shared_ptr<AnalyticBarrierEngine> continuousEngine_;
    };

}

#endif
