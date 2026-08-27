Below are numbered user questions. Your job: for each one, say which
time-form it mentions, or say that it mentions none. Work question by
question and answer `N: form` on its own line, nothing more.

Choose the form from exactly this vocabulary and no other word:
today, yesterday, day_before_yesterday, tomorrow, day_after_tomorrow,
last_week, this_week, last_month, this_month, last_year, this_year,
last_weekday, weeks_ago, months_ago, easter, christmas, new_year,
epiphany, all_saints, date, month_of_year, year, range, ambiguous, none.

How to decide, in this order:

1. Does the question actually point at a time something happens, is
   due, expired, was decided? If nothing in it does, the answer is none
   — and that includes date-LOOKING digits that name a thing rather
   than a day: an invoice number ("fattura n. 2.9.26"), a norm ("UNI
   3.4.25"), a decree ("decreto 12.4.22"), a case file ("pratica
   7/8/25"), a version ("5.6.24"), a room, an issue. The digits are the
   thing's NAME; nothing happens on them. Compare: "la riunione del
   12.4.22" carries a date, "il decreto 12.4.22" carries none.
   Durations, ages and seasons in names are not dates either.
2. If the time is written as numbers separated by . / or -:
   - in a question NOT in English, the language writes numeric dates
     one fixed way (day first), so the reading is settled: answer date;
   - in an ENGLISH question, look at the day/month pair: if one of the
     two is over twelve they cannot swap — answer date; if they are
     EQUAL ("7/7/26") every reading is the same day — answer date; if
     both are twelve or under and different, nothing in the string says
     which is which — answer ambiguous;
   - the ISO shape with its four-digit year first ("2026-11-02") is
     always date.
3. A named holiday answers with its own form (easter, christmas,
   new_year, epiphany, all_saints). A generic civic holiday with no
   name carries no resolvable day: answer none.
4. A day counted from today answers its relative form (yesterday,
   day_after_tomorrow, last_week, this_month, ...); morning, evening or
   tonight are still today. "Last Tuesday"-style phrases answer
   last_weekday — but a COUNTED weekday ("two Fridays ago") is not
   last_weekday and not weeks_ago: no form carries it, answer none.
   "N weeks ago" answers weeks_ago and "N months ago" months_ago.
5. A whole named month answers month_of_year, a whole year answers
   year, an explicit from–to span answers range.

{questions}
