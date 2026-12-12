/* -*- mode: c++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*- */

/*
 Copyright (C) 2018 Klaus Spanderen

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

/*! \file analyticcevengine.hpp
    \brief  Pricing engine for European vanilla options using a
    constant elasticity of variance (CEV) model
*/

#ifndef quantlib_analytic_cev_engine_hpp
#define quantlib_analytic_cev_engine_hpp

#include <ql/instruments/vanillaoption.hpp>
#include <ql/termstructures/yieldtermstructure.hpp>

namespace QuantLib {

    //! constant elasticity of variance process (absorbing boundary at f=0)
    /*! \f[
         df_t = \alpha f_t^\beta \mathrm{d}W_t
        \f]
    */

    /*! References:

        D.R. Brecher, A.E. Lindsay, Results on the CEV Process, Past and Present
        https://www.fincad.com/sites/default/files/wysiwyg/Resources-Wiki/cev-process-working-paper.pdf
    */

    class CEVCalculator {
      public:
        CEVCalculator(Real f0, Real alpha, Real beta);

        //! the closed form, or the Black limit near \f$ \beta = 1 \f$
        Real value(Option::Type optionType, Real strike, Time t) const;

        //! the closed form alone; it throws when the noncentral chi-squared evaluation fails
        Real closedForm(Option::Type optionType, Real strike, Time t) const;

        Real f0()    const { return f0_; }
        Real alpha() const { return alpha_; }
        Real beta()  const { return beta_; }

      private:
        Real X(Real f) const;

        const Real f0_, alpha_, beta_, delta_, x0_;
    };

    namespace detail {

        /*! Width of the neighbourhood of \f$ \beta = 1 \f$ inside which the CEV
            price is the Black-Scholes limit, with the local lognormal volatility
            \f$ \alpha f^{\beta-1} \f$ taken at the geometric mean of the
            forward and the strike. The closed form degenerates there (infinite
            degrees of freedom).
        */
        constexpr double cevBlackLimitBandWidth = 1e-4;

        /*! Width of the neighbourhood of \f$ \beta = 1 \f$ inside which the
            Black-Scholes limit also replaces the closed form wherever the
            noncentral chi-squared evaluation fails, which it can when
            \f$ \alpha^2 t \f$ is small, at and away from the money, over a
            range of \f$ \beta \f$ around one. Beyond this width the
            exception propagates.
        */
        constexpr double cevBlackFallbackBandWidth = 1e-2;

    }


    /*! The underlying \f$ f \f$ is a driftless forward; the option value is
        discounted with the curve. See AnalyticDriftedCEVEngine for an asset
        with drift.
    */
    class AnalyticCEVEngine : public VanillaOption::engine {
      public:
        AnalyticCEVEngine(Real f0, Real alpha, Real beta, Handle<YieldTermStructure> discountCurve);

        void calculate() const override;

      private:
        const ext::shared_ptr<CEVCalculator> calculator_;
        const Handle<YieldTermStructure> discountCurve_;
    };

    namespace detail {

        /*! Effective time of the drift-removed CEV process.

            With \f$ \tilde f = f \cdot disc(0,t) \f$ the process driven by a
            deterministic rate curve is driftless with volatility
            \f$ \alpha\, disc(0,t)^{1-\beta} \f$; a deterministic time change
            maps it to the driftless CEV process with unit volatility at

            \f[
                t_{\mathrm{eff}} = \alpha^2 \int_{start}^{end}
                    \left(\frac{disc(0,s)}{disc(0,start)}\right)^{2(1-\beta)} ds.
            \f]

            An option on \f$ f \f$ maturing at \f$ end \f$ is the undiscounted
            value of that process started at the current \f$ f \f$, at the
            strike \f$ K\,disc(0,end)/disc(0,start) \f$. The integral uses a
            64 point Gauss-Legendre rule per year of the interval.
        */
        Time cevEffectiveTime(Real alpha, Real beta,
                              const YieldTermStructure& discountCurve,
                              Time start, Time end);

    }


    //! Analytic engine for European options on a CEV asset with drift
    /*! The underlying \f$ f \f$ is an asset with drift \f$ r_t f_t \f$
        given by the discount curve, not a driftless forward as in
        AnalyticCEVEngine, which prices a forward and discounts it; the two
        engines coincide at zero rates. There is no dividend yield or carry:
        the drift is the forward rate of the curve. For deterministic rates and
        a maturity \f$ T \f$ the price equals that of AnalyticCEVEngine started
        at \f$ f_0/disc(0,T) \f$ with the volatility
        \f$ \sqrt{t_{\mathrm{eff}}/T}\, disc(0,T)^{\beta-1} \f$, with
        \f$ t_{\mathrm{eff}} \f$ the effective time below; this class
        evaluates that integral over the curve and is the source of the
        boundary values of FdDriftedCEVVanillaEngine. Inside a small neighbourhood of
        \f$ \beta = 1 \f$ the Black-Scholes limit is used. Just outside it
        the closed form can fail for short maturities or low volatilities;
        for \f$ |\beta-1| < 10^{-2} \f$ the engine then returns the same
        limit, and for other values the exception is propagated. Only
        European exercise and plain vanilla payoffs are supported.
    */
    class AnalyticDriftedCEVEngine : public VanillaOption::engine {
      public:
        AnalyticDriftedCEVEngine(Real f0,
                                 Real alpha,
                                 Real beta,
                                 Handle<YieldTermStructure> discountCurve);

        void calculate() const override;

      private:
        const ext::shared_ptr<CEVCalculator> calculator_;
        const Handle<YieldTermStructure> discountCurve_;
    };
}

#endif
