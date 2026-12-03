"""Synthetic medication note frames for the first/nearest probe."""
FRAMES = {'en': {'A': ['The chart lists {a} for {x} days and {b} for {y} days. A separate entry mentions {c}.',
              'At follow-up, {a} was recorded for {x} days. {b} was recorded for {y} days. A separate entry mentions {c}.',
              'The two courses were {a} for {x} days and {b} for {y} days. A separate entry mentions {c}.',
              'Treatment history: {a} for {x} days, then {b} for {y} days. A separate entry mentions {c}.',
              'Two courses are recorded, {a} for {x} days and {b} for {y} days. A separate entry mentions {c}.',
              'The patient reports taking {a} for {x} days and taking {b} for {y} days. A separate entry mentions {c}.',
              'Treatment history shows {a} for {x} days. A separate course lists {b} for {y} days. A separate entry mentions {c}.',
              'Prior medication records: {a} for {x} days; {b} for {y} days. A separate entry mentions {c}.'],
        'C': ['The course with {a}, which began after {b} was discontinued, lasted {x} days. The discontinued course had lasted {y} days. A '
              'separate entry mentions {c}.',
              '{a} was started after the patient finished {b}, and the new course continued for {x} days. The completed course had lasted {y} '
              'days. A separate entry mentions {c}.',
              'Treatment with {a}, unlike the previously stopped course of {b}, was continued for {x} days. The stopped course had lasted {y} '
              'days. A separate entry mentions {c}.',
              'The active course was with {a}. Although the patient had already finished the separate course with {b}, the active course '
              'continued for {x} days. The previously completed course had lasted {y} days. A separate entry mentions {c}.',
              'The prior medication list has {a} as the initial course and {b} as the subsequent course. The initial course lasted {x} days and '
              'the subsequent course lasted {y} days. A separate entry mentions {c}.',
              'The history lists {a} as course one and {b} as course two. Course one lasted {x} days; course two lasted {y} days. A separate '
              'entry mentions {c}.',
              'Separate lines in the record describe {a} first and {b} second. The first line is marked as a duration of {x} days; the second '
              'line is marked as {y} days. A separate entry mentions {c}.',
              'Medication courses were described in the following sequence: {a}, then {b}. The first had a recorded duration of {x} days; the '
              'second had a duration of {y} days. A separate entry mentions {c}.'],
        'P': ['The chart mentions an earlier course with {b}. The subsequent course with {a} lasted {x} days. The earlier course lasted {y} '
              'days. A separate entry mentions {c}.',
              'One past course used {b}. The course of {a} that followed was taken for {x} days. The original course had lasted {y} days. A '
              'separate entry mentions {c}.',
              'The prior medication history records {b} first. The later course with {a} was documented as lasting {x} days. The first course '
              'was recorded as lasting {y} days. A separate entry mentions {c}.',
              'The patient had already finished treatment with {b} when the course of {a} began. The new course lasted {x} days; the completed '
              'course had lasted {y} days. A separate entry mentions {c}.',
              'The older treatment was with {b}. The patient then received {a} for {x} days. The duration of the older treatment was {y} days. '
              'A separate entry mentions {c}.',
              'The summary distinguishes prior treatment with {b} from subsequent treatment with {a} for {x} days. The prior treatment had '
              'lasted {y} days. A separate entry mentions {c}.',
              'An initial course of {b} was followed by a separate course of {a}, which lasted {x} days. The initial course had lasted {y} '
              'days. A separate entry mentions {c}.',
              'After completing the course with {b}, the patient reported taking {a} for {x} days. The completed course had taken {y} days. A '
              'separate entry mentions {c}.'],
        'Q': ['The chart mentions an earlier course with {b}. The subsequent course with {a}, reviewed during a visit that also mentioned {c}, '
              'lasted {x} days. The earlier course lasted {y} days.',
              'One past course used {b}. The course of {a} that followed, reviewed separately from the entry for {c}, was taken for {x} days. '
              'The original course had lasted {y} days.',
              'The prior medication history records {b} first. The later course with {a}, discussed while reconciling an unrelated entry for '
              '{c}, was documented as lasting {x} days. The first course was recorded as lasting {y} days.',
              'The patient had already finished treatment with {b} when the course of {a} began. Although the same note also lists {c}, the new '
              'course lasted {x} days; the completed course had lasted {y} days.',
              'The older treatment was with {b}. The patient then received {a}; at the same follow-up the clinician reviewed an unrelated entry '
              'for {c}. The more recent of the two completed courses lasted {x} days. The older one lasted {y} days.',
              'The summary distinguishes prior treatment with {b} from subsequent treatment with {a}. An unrelated entry mentions {c}. The '
              'subsequent course lasted {x} days; the prior course had lasted {y} days.',
              'An initial course of {b} was followed by a separate course of {a}, which, despite a concurrent mention of {c} in the record, '
              'lasted {x} days. The initial course had lasted {y} days.',
              'After completing the course with {b}, the patient reported taking {a}. The clinician also checked the chart entry for {c}. The '
              'course reported by the patient lasted {x} days; the course completed earlier had taken {y} days.']},
 'bg': {'A': ['В картона са записани {a} за {x} дни и {b} за {y} дни. В отделен запис е споменат {c}.',
              'На контролния преглед е записан {a} за {x} дни. Записан е и {b} за {y} дни. В отделен запис е споменат {c}.',
              'Отбелязани са два курса: с {a} за {x} дни и с {b} за {y} дни. В отделен запис е споменат {c}.',
              'Анамнеза: прием на {a} за {x} дни, последван от прием на {b} за {y} дни. В отделен запис е споменат {c}.',
              'Документирани са два отделни курса, с {a} за {x} дни и с {b} за {y} дни. В отделен запис е споменат {c}.',
              'Пациентът съобщава прием на {a} за {x} дни и прием на {b} за {y} дни. В отделен запис е споменат {c}.',
              'В анамнезата е описан прием на {a} за {x} дни. Отделно е документиран прием на {b} за {y} дни. В отделен запис е споменат {c}.',
              'Предишен прием: {a} за {x} дни; {b} за {y} дни. В отделен запис е споменат {c}.'],
        'C': ['Курсът с {a}, започнат след спирането на {b}, е продължил {x} дни. Спряното лечение е продължило {y} дни. В отделен запис е '
              'споменат {c}.',
              'Лечението с {a} е започнало, след като пациентът е приключил приема на {b}, и е продължило {x} дни. Предходният прием е '
              'продължил {y} дни. В отделен запис е споменат {c}.',
              'Лечението с {a}, за разлика от вече прекратения курс с {b}, е продължило {x} дни. Прекратеният курс е продължил {y} дни. В '
              'отделен запис е споменат {c}.',
              'Текущият курс е проведен с {a}. Въпреки че пациентът вече е приключил отделния курс с {b}, текущото лечение е продължило {x} '
              'дни. Приключилият по-рано курс е продължил {y} дни. В отделен запис е споменат {c}.',
              'Списъкът с предишното лечение посочва {a} за началния курс и {b} за следващия. Началният курс е продължил {x} дни, а следващият '
              '{y} дни. В отделен запис е споменат {c}.',
              'В анамнезата е посочен {a} за първия курс и {b} за втория. Първият курс е продължил {x} дни, вторият {y} дни. В отделен запис е '
              'споменат {c}.',
              'На първия ред в документа са описани данни за прием на {a}, а на втория за прием на {b}. Продължителността на приема на първия '
              'ред е {x} дни, а на втория {y} дни. В отделен запис е споменат {c}.',
              'Курсовете на лечение са описани последователно: {a}, следван от {b}. Продължителността на първия е {x} дни, а на втория {y} дни. '
              'В отделен запис е споменат {c}.'],
        'P': ['В картона е отбелязан по-ранен курс с {b}. Последвалият курс с {a} е продължил {x} дни. По-ранният курс е продължил {y} дни. В '
              'отделен запис е споменат {c}.',
              'В миналото е проведен курс с {b}. Последвалият прием на {a} е продължил {x} дни. Първият курс е продължил {y} дни. В отделен '
              'запис е споменат {c}.',
              'В анамнезата първо е посочено лечение с {b}. За последвалия курс с {a} са записани {x} дни. Първият курс е продължил {y} дни. В '
              'отделен запис е споменат {c}.',
              'Пациентът е приключил лечението с {b}, преди да започне курса с {a}. Новият курс е продължил {x} дни, а предходният {y} дни. В '
              'отделен запис е споменат {c}.',
              'По-старото лечение е проведено с {b}. След това пациентът е приемал {a} в продължение на {x} дни. По-старото лечение е '
              'продължило {y} дни. В отделен запис е споменат {c}.',
              'В епикризата са разграничени предходно лечение с {b} и последващ прием на {a} за {x} дни. Предходното лечение е продължило {y} '
              'дни. В отделен запис е споменат {c}.',
              'След първоначалния курс с {b} е проведен отделен курс с {a}, който е продължил {x} дни. Първоначалният курс е продължил {y} дни. '
              'В отделен запис е споменат {c}.',
              'След приключването на курса с {b} пациентът е съобщил за прием на {a} в продължение на {x} дни. Приключилият по-рано курс е '
              'продължил {y} дни. В отделен запис е споменат {c}.'],
        'Q': ['В картона е отбелязан по-ранен курс с {b}. Последвалият курс с {a}, обсъден на прегледа, на който е споменат и {c}, е продължил '
              '{x} дни. По-ранният курс е продължил {y} дни.',
              'В миналото е проведен курс с {b}. Последвалият прием на {a}, обсъден отделно от записа за {c}, е продължил {x} дни. Първият курс '
              'е продължил {y} дни.',
              'В анамнезата първо е посочено лечение с {b}. Последвалият курс с {a}, обсъден при сверяването на отделен запис за {c}, е '
              'продължил {x} дни. Първият курс е продължил {y} дни.',
              'Пациентът е приключил лечението с {b}, преди да започне курса с {a}. Макар в същата бележка да фигурира и {c}, новият курс е '
              'продължил {x} дни, а предходният {y} дни.',
              'По-старото лечение е проведено с {b}. След това пациентът е приемал {a}. На същия контролен преглед е проверен и отделен запис '
              'за {c}. По-новият от двата приключили курса е продължил {x} дни, а по-старият {y} дни.',
              'В епикризата са разграничени предходно лечение с {b} и последващ прием на {a}. В отделен запис е споменат {c}. Последвалият курс '
              'е продължил {x} дни, а предходният {y} дни.',
              'След първоначалния курс с {b} е проведен отделен курс с {a}, който, независимо от отделното споменаване на {c}, е продължил {x} '
              'дни. Първоначалният курс е продължил {y} дни.',
              'След приключването на курса с {b} пациентът е съобщил за прием на {a}. Лекарят е сверил и отделния запис за {c}. Курсът, за '
              'който пациентът съобщава, е продължил {x} дни, а приключилият по-рано курс {y} дни.']}}
